#!/usr/bin/env python3
"""二维机器人连续行走（单文件交互演示），2026-10-07。

安装: python -m pip install "mujoco>=3.3,<4" numpy
macOS: mjpython planar_walk_live.py
Windows/Linux: python planar_walk_live.py
无界面核验: python planar_walk_live.py --headless --steps 24

Space 暂停/继续，R 重新开始，S 切换侧视/斜视，Esc 关闭。
窗口中正常速度为物理仿真的 1 倍速；不制作视频。
模型已经内嵌，无需另找 XML 文件。

默认单步 0.30 m，摆动 0.60 s，双脚过渡 0.16 s；稳定段约 0.395 m/s。
已在 MuJoCo 3.15.0 中核验 24 次交替落脚：平均 0.3947 m/s，
无关节范围超限、无力矩饱和、无非脚部撞地；这不是鲁棒性保证。
身体在单脚支撑阶段也持续前进。采用类似线性倒立摆的身体轨迹、
雅可比任务反馈、逆动力学、压力中心约束及双脚承重分配。
仅在初始化/按 R 重新开始时设置姿态；动力学中只发送六个关节力矩。
没有骨盆固定或人为托举力。二维约束抑制侧向运动，尚未验证三维平衡、
复杂地形或推扰恢复。只对本文件的默认参数进行验证。

参考: https://underactuated.mit.edu/humanoids.html
      https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html
"""
from pathlib import Path
import argparse
import json
import sys
import threading
import time

try:
    import numpy as np
    import mujoco as mj
except ImportError as exc:
    raise SystemExit('请先安装依赖: python -m pip install "mujoco>=3.3,<4" numpy') from exc

MODEL_XML = r'''
<mujoco model="simple_human_legs_torso_2d">
  <compiler angle="radian" autolimits="true" />
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="60" cone="elliptic" />
  <statistic center="0 0 0.78" extent="1.6" />
  <visual>
    <global azimuth="90" elevation="0" offwidth="900" offheight="900" />
    <headlight ambient="0.4 0.4 0.4" diffuse="0.7 0.7 0.7" specular="0.2 0.2 0.2" />
    <rgba haze="0.92 0.94 0.97 1" />
  </visual>
  <default>
    <joint type="hinge" limited="true" damping="1.5" armature="0.01" />
    <geom contype="1" conaffinity="1" condim="3" friction="0.8 0.005 0.0001" solref="0.02 1" />
    <site type="sphere" size="0.048" rgba="0.24 0.28 0.34 1" />
    <general ctrllimited="true" forcelimited="true" dyntype="none" gaintype="fixed" biastype="affine" />
    <default class="left">
      <geom rgba="0.20 0.52 0.86 1" />
    </default>
    <default class="right">
      <geom rgba="0.96 0.51 0.22 1" />
    </default>
  </default>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.82 0.88 0.95" rgb2="0.97 0.98 1" width="256" height="1536" />
    <texture name="floor_grid" type="2d" builtin="checker" rgb1="0.88 0.90 0.93" rgb2="0.76 0.80 0.85" width="512" height="512" />
    <material name="floor_material" texture="floor_grid" texrepeat="8 8" texuniform="true" reflectance="0.05" />
  </asset>
  <worldbody>
    <camera name="side_view" pos="0 -4 0.80" xyaxes="1 0 0 0 0 1" fovy="30" />
    <light name="key_light" pos="1 -2 3" dir="-0.3 0.5 -1" directional="true" />
    <geom name="ground" type="plane" size="0 0 0.1" material="floor_material" />
    <body name="pelvis" pos="0 0 0.937">
      <joint name="root_x" type="slide" axis="1 0 0" limited="false" damping="0" armature="0" stiffness="0" frictionloss="0" />
      <joint name="root_z" type="slide" axis="0 0 1" limited="false" damping="0" armature="0" stiffness="0" frictionloss="0" />
      <joint name="root_pitch" type="hinge" axis="0 1 0" limited="false" damping="0" armature="0" stiffness="0" frictionloss="0" />
      <geom name="pelvis_geom" type="box" size="0.085 0.15 0.055" mass="8" rgba="0.30 0.36 0.44 1" />
      <site name="pelvis_center" size="0.018" rgba="0.95 0.95 0.95 1" />
      <geom name="waist_visual" type="cylinder" pos="0 0 0.09" size="0.065 0.06" mass="0" contype="0" conaffinity="0" rgba="0.24 0.28 0.34 1" />
      <body name="torso" pos="0 0 0.35">
        <geom name="torso_geom" type="box" size="0.10 0.18 0.25" mass="20" rgba="0.40 0.49 0.59 1" />
      </body>
      <body name="left_thigh" pos="0 0.10 -0.06" childclass="left">
        <joint name="left_hip" axis="0 -1 0" range="-0.523599 1.396263" />
        <geom name="left_thigh_geom" type="capsule" fromto="0 0 0 0 0 -0.40" size="0.045" mass="4" />
        <site name="left_hip_marker" size="0.050" />
        <body name="left_shin" pos="0 0 -0.40">
          <joint name="left_knee" axis="0 1 0" range="0 2.094395" />
          <geom name="left_shin_geom" type="capsule" fromto="0 0 0 0 0 -0.40" size="0.035" mass="3" />
          <site name="left_knee_marker" />
          <body name="left_foot" pos="0 0 -0.40">
            <joint name="left_ankle" axis="0 -1 0" range="-0.610865 0.436332" />
            <geom name="left_foot_geom" type="box" pos="0.055 0 -0.05" size="0.13 0.06 0.025" mass="1" />
            <site name="left_ankle_marker" size="0.036" />
            <site name="left_sole" type="box" pos="0.055 0 -0.075" size="0.125 0.055 0.001" rgba="0.1 0.15 0.22 0.8" />
          </body>
        </body>
      </body>
      <body name="right_thigh" pos="0 -0.10 -0.06" childclass="right">
        <joint name="right_hip" axis="0 -1 0" range="-0.523599 1.396263" />
        <geom name="right_thigh_geom" type="capsule" fromto="0 0 0 0 0 -0.40" size="0.045" mass="4" />
        <site name="right_hip_marker" size="0.050" />
        <body name="right_shin" pos="0 0 -0.40">
          <joint name="right_knee" axis="0 1 0" range="0 2.094395" />
          <geom name="right_shin_geom" type="capsule" fromto="0 0 0 0 0 -0.40" size="0.035" mass="3" />
          <site name="right_knee_marker" />
          <body name="right_foot" pos="0 0 -0.40">
            <joint name="right_ankle" axis="0 -1 0" range="-0.610865 0.436332" />
            <geom name="right_foot_geom" type="box" pos="0.055 0 -0.05" size="0.13 0.06 0.025" mass="1" />
            <site name="right_ankle_marker" size="0.036" />
            <site name="right_sole" type="box" pos="0.055 0 -0.075" size="0.125 0.055 0.001" rgba="0.1 0.15 0.22 0.8" />
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <equality>
    <weld name="pelvis_support" body1="pelvis" active="false" />
  </equality>
  <actuator>
    <general name="left_hip_target" joint="left_hip" gainprm="180 0 0" biasprm="0 -180 -15" ctrlrange="-0.523599 1.396263" forcerange="-100 100" />
    <general name="left_knee_target" joint="left_knee" gainprm="160 0 0" biasprm="0 -160 -12" ctrlrange="0 2.094395" forcerange="-100 100" />
    <general name="left_ankle_target" joint="left_ankle" gainprm="90 0 0" biasprm="0 -90 -8" ctrlrange="-0.610865 0.436332" forcerange="-60 60" />
    <general name="right_hip_target" joint="right_hip" gainprm="180 0 0" biasprm="0 -180 -15" ctrlrange="-0.523599 1.396263" forcerange="-100 100" />
    <general name="right_knee_target" joint="right_knee" gainprm="160 0 0" biasprm="0 -160 -12" ctrlrange="0 2.094395" forcerange="-100 100" />
    <general name="right_ankle_target" joint="right_ankle" gainprm="90 0 0" biasprm="0 -90 -8" ctrlrange="-0.610865 0.436332" forcerange="-60 60" />
  </actuator>
</mujoco>
'''

def quintic(p0,v0,a0,p1,v1,a1,T,u):
    c0=p0;c1=v0*T;c2=a0*T*T/2
    b0=p1-c0-c1-c2;b1=v1*T-c1-2*c2;b2=a1*T*T-2*c2
    c3=10*b0-4*b1+b2/2;c4=-15*b0+7*b1-b2;c5=6*b0-3*b1+b2/2
    return c0+c1*u+c2*u*u+c3*u**3+c4*u**4+c5*u**5

class DynamicPlanner:
    def __init__(self,step=.30,swing=.60,shift=.16,height=.899,lift=.075,pitch=.405,center=.035,launch=.52):
        self.step,self.swing,self.shift,self.height,self.lift,self.pitch=step,swing,shift,height,lift,pitch
        self.stand=.5;self.launch=launch;self.period=swing+shift;self.center=center
        self.omega=np.sqrt(9.81/.90)
        self.kappa=self.omega/np.tanh(self.omega*swing/2)
        self.A=step/(2+self.kappa*shift)
        self.vend=self.kappa*self.A;self.aend=self.omega**2*self.A
        self.initial_x=self.center-self.A-.5*self.vend*self.launch

    def reference(self,t):
        xfeet=np.array([-self.step,0.]);z=np.full(2,.075);angle=np.zeros(2)
        support=[0,1];weights=np.array([.5,.5]);phase='stand';count=0
        px=self.initial_x
        if t>=self.stand and t<self.stand+self.launch:
            u=(t-self.stand)/self.launch
            px=quintic(self.initial_x,0,0,self.center-self.A,self.vend,-self.aend,self.launch,u)
            phase='launch'
        elif t>=self.stand+self.launch:
            t-=self.stand+self.launch
            n=int(t/self.period); local=t-n*self.period
            move=n%2;stance=1-move
            xfeet[stance]=n*self.step;xfeet[move]=(n-1)*self.step
            if local<self.swing:
                u=local/self.swing
                px=n*self.step+self.center+self.A*np.sinh(self.omega*(local-self.swing/2))/np.sinh(self.omega*self.swing/2)
                s=3*u*u-2*u*u*u
                xfeet[move]+=2*self.step*s
                z[move]+=self.lift*np.sin(np.pi*u)**2
                # Plantarflex early to respect ankle limits; level the foot
                # during late swing so the toe clears the ground before landing.
                relax_u=np.clip((u-.35)/.65,0.,1.)
                relax=1-.6*(10*relax_u**3-15*relax_u**4+6*relax_u**5)
                angle[move]=self.pitch*np.sin(np.pi*u)**2*relax
                support=[stance];weights[:]=0;weights[stance]=1
                phase='left swing' if move==0 else 'right swing';count=n
            else:
                u=(local-self.swing)/self.shift
                xfeet[move]=(n+1)*self.step
                px=n*self.step+quintic(self.center+self.A,self.vend,self.aend,self.step+self.center-self.A,self.vend,-self.aend,self.shift,u)
                phase='transfer';count=n+1
        ref=np.array([px,self.height,0,xfeet[0],z[0],angle[0],xfeet[1],z[1],angle[1]])
        return ref,support,phase,count,weights

    def state(self,t):
        eps=1e-4
        p,s,phase,count,w=self.reference(t)
        pm=self.reference(t-eps)[0];pp=self.reference(t+eps)[0]
        return p,(pp-pm)/(2*eps),(pp-2*p+pm)/eps**2,s,phase,count,w


def leg_ik(pelvis_x,pelvis_z,foot_x,foot_z,pitch=0.):
    dx=foot_x-pelvis_x
    dz=foot_z-(pelvis_z-0.06)
    knee=np.arccos(np.clip((dx*dx+dz*dz-0.4**2-0.4**2)/(2*0.4**2),-1,1))
    hip=np.arctan2(dx,-dz)+knee/2
    ankle=knee-hip-pitch
    return [hip,knee,ankle]

class TorqueControllerBase:
    def __init__(self,m,d,planner):
        self.m,self.d,self.plan=m,d,planner
        self.feet=[m.body('left_foot').id,m.body('right_foot').id]
        # Use the same six actuators and physical torque limits as the source.
        # Only their control interface becomes direct torque, for inverse dynamics.
        m.actuator_gainprm[:]=0
        m.actuator_gainprm[:,0]=1
        m.actuator_biasprm[:]=0
        m.actuator_ctrlrange[:]=m.actuator_forcerange
        self.limit=m.actuator_forcerange[:,1].copy()
        self.kp=np.array([100,200,140,400,400,200,400,400,200.])
        self.kd=2*np.sqrt(self.kp)
        self.max_raw=0.
        self.saturated=0
        self.wrenches=[]

    def coordinates(self):
        m,d=self.m,self.d
        J=np.zeros((9,9)); J[:3,:3]=np.eye(3)
        Jdq=np.zeros(9)
        actual=np.zeros(9)
        actual[:3]=[d.qpos[0],d.qpos[1]+m.body_pos[m.body('pelvis').id,2],d.qpos[2]]
        for i,b in enumerate(self.feet):
            jp,jr,jdp,jdr=[np.zeros((3,9)) for _ in range(4)]
            mj.mj_jacBody(m,d,jp,jr,b)
            mj.mj_jacDot(m,d,jdp,jdr,d.xpos[b],b)
            row=3+3*i
            J[row:row+3]=np.vstack([jp[0],jp[2],jr[1]])
            Jdq[row:row+3]=np.vstack([jdp[0],jdp[2],jdr[1]])@d.qvel
            k=3+3*i
            actual[row:row+3]=[d.xpos[b,0],d.xpos[b,2],d.qpos[2]-d.qpos[k]+d.qpos[k+1]-d.qpos[k+2]]
        return actual,J,Jdq


def contacts(m,d):
    """Measured ground normal forces; these are never imposed on the model."""
    normal=np.zeros(2)
    ground=m.geom('ground').id
    feet=[m.geom('left_foot_geom').id,m.geom('right_foot_geom').id]
    other=False
    for ci in range(d.ncon):
        con=d.contact[ci]
        pair=(int(con.geom1),int(con.geom2))
        if ground not in pair:
            continue
        f=np.zeros(6)
        mj.mj_contactForce(m,d,ci,f)
        for i,foot in enumerate(feet):
            if foot in pair:
                normal[i]+=max(0.,f[0])
        if not any(foot in pair for foot in feet) and f[0]>1:
            other=True
    return normal,other


def foot_clearance(m,d,side):
    g=m.geom(side+'_foot_geom').id
    R=d.geom_xmat[g].reshape(3,3)
    return float(d.geom_xpos[g,2]-np.abs(R[2])@m.geom_size[g])



class WalkingController(TorqueControllerBase):
    def control(self):
        m,d=self.m,self.d
        ref,vel,acc,support,phase,count,weights=self.plan.state(d.time)
        actual,J,Jdq=self.coordinates()
        command=acc+self.kp*(ref-actual)+self.kd*(vel-J@d.qvel)-Jdq
        qdd=np.linalg.solve(J,command)
        M=np.zeros((9,9))
        try:
            mj.mj_fullM(m,d,M)
        except TypeError:
            mj.mj_fullM(m,M,d.qM)
        required=M@qdd+d.qfrc_bias-d.qfrc_passive
        # Keep the required pressure point inside the support foot. The only
        # relaxed task is forward pelvis acceleration; height, pitch and feet
        # remain the higher-priority tasks.
        if len(support)==1:
            e=np.zeros(9);e[0]=1.
            response=M@np.linalg.solve(J,e)
            foot_x=actual[3+3*support[0]]
            lower,upper=foot_x-.065,foot_x+.175
            rootx,rootz=actual[:2]
            numer=rootx*required[1]-required[2]-rootz*required[0]
            numer_s=rootx*response[1]-response[2]-rootz*response[0]
            # a*delta <= b, with delta added to requested x acceleration.
            inequalities=[(lower*response[1]-numer_s,numer-lower*required[1]),
                          (numer_s-upper*response[1],upper*required[1]-numer),
                          (-response[1],required[1]-50),
                          (response[0]-.75*response[1],.75*required[1]-required[0]),
                          (-response[0]-.75*response[1],.75*required[1]+required[0])]
            low,high=-100.,100.
            for a,b in inequalities:
                if a>1e-10:high=min(high,b/a)
                elif a<-1e-10:low=max(low,b/a)
            if low<=high:
                delta=float(np.clip(0.,low,high))
                required+=response*delta
        if len(support)==2 and required[1]>1:
            cop=d.qpos[0]-(required[2]+actual[1]*required[0])/required[1]
            foot_x=np.array([actual[3],actual[6]])
            order=np.argsort(foot_x);back,front=order
            frac=np.clip((cop-foot_x[back]-.035)/max(.01,foot_x[front]-foot_x[back]),0,1)
            weights[front]=frac;weights[back]=1-frac
        Jc=np.concatenate([J[3+3*i:6+3*i] for i in support],axis=0)
        force=np.zeros(3*len(support))
        for k,i in enumerate(support):force[k*3:k*3+2]=weights[i]*required[:2]
        residual=required[2]-(Jc.T@force)[2]
        for k,i in enumerate(support):force[k*3+2]=weights[i]*residual
        tau=(required-Jc.T@force)[3:]
        self.max_raw=max(self.max_raw,float(np.max(abs(tau))))
        self.saturated+=int(np.any(abs(tau)>self.limit))
        d.ctrl[:]=np.clip(tau,-self.limit,self.limit)
        return phase,count,ref,force


class Simulation:
    def __init__(self):
        self.model=mj.MjModel.from_xml_string(MODEL_XML)
        self.data=mj.MjData(self.model)
        self.plan=DynamicPlanner()
        assert (self.model.nq,self.model.nv,self.model.nu)==(9,9,6)
        self.reset()

    def reset(self):
        m,d,p=self.model,self.data,self.plan
        mj.mj_resetData(m,d)
        ref=p.reference(0)[0]
        d.qpos[:3]=[ref[0],ref[1]-m.body_pos[m.body('pelvis').id,2],0]
        for i in range(2):
            d.qpos[3+3*i:6+3*i]=leg_ik(ref[0],ref[1],ref[3+3*i],ref[4+3*i])
        mj.mj_forward(m,d)
        self.controller=WalkingController(m,d,p)
        self.airborne=[False,False]
        self.touchdowns=[]
        self.initial_x=float(d.qpos[0])
        self.initial_y=d.xpos[:,1].copy()
        self.steady_start=None
        self.max_pitch=0.;self.max_lateral=0.;self.max_joint_violation=0.
        self.max_torque=np.zeros(6);self.min_steady_speed=float('inf')
        self.max_cop_violation=0.;self.max_friction_ratio=0.
        self.non_foot_contact=False;self.max_loaded_foot_error=0.
        self.clearance_peak=np.zeros(2)
        self.last_phase='stand'

    def step(self):
        m,d,p=self.model,self.data,self.plan
        mj.mj_forward(m,d)
        phase,count,ref,force=self.controller.control()
        mj.mj_forward(m,d)
        actual_force,other=contacts(m,d)
        self.non_foot_contact|=other
        clearance=np.array([foot_clearance(m,d,s) for s in ['left','right']])
        self.clearance_peak=np.maximum(self.clearance_peak,clearance)
        for i in range(2):
            if actual_force[i]<5 and clearance[i]>.003:
                self.airborne[i]=True
            if self.airborne[i] and actual_force[i]>40:
                self.touchdowns.append({'time_s':round(float(d.time),4),
                    'side':['left','right'][i],
                    'ankle_x_m':float(d.xpos[self.controller.feet[i],0])})
                self.airborne[i]=False
        self.max_torque=np.maximum(self.max_torque,abs(d.actuator_force))
        self.max_pitch=max(self.max_pitch,abs(d.qpos[2]))
        self.max_lateral=max(self.max_lateral,float(np.max(abs(d.xpos[:,1]-self.initial_y))))
        violation=np.maximum(m.jnt_range[3:,0]-d.qpos[3:],d.qpos[3:]-m.jnt_range[3:,1])
        self.max_joint_violation=max(self.max_joint_violation,float(np.max(violation)))
        if d.time>=p.stand+p.launch+1e-6:
            if self.steady_start is None:self.steady_start=(float(d.time),float(d.qpos[0]))
            self.min_steady_speed=min(self.min_steady_speed,float(d.qvel[0]))
        for fx,fz,my in force.reshape(-1,3):
            if fz>20:
                cp=(-my-.075*fx)/fz
                self.max_cop_violation=max(self.max_cop_violation,-.075-cp,cp-.185)
                self.max_friction_ratio=max(self.max_friction_ratio,abs(fx)/fz)
        for i in p.reference(d.time)[1]:
            if actual_force[i]>100:
                error=abs(d.xpos[self.controller.feet[i],0]-ref[3+3*i])
                self.max_loaded_foot_error=max(self.max_loaded_foot_error,float(error))
        if np.any(d.eq_active) or np.any(d.qfrc_applied) or np.any(d.xfrc_applied):
            raise RuntimeError('检测到外部施力或骨盆固定。请按 R 重新开始默认演示。')
        if not np.isfinite(d.qpos).all() or d.qpos[1]+.937<.65 or abs(d.qpos[2])>.6:
            raise RuntimeError(f'仿真在 {d.time:.2f} 秒失稳，请按 R 重置。')
        self.last_phase=phase
        mj.mj_step(m,d)

    def report(self):
        d,p,c=self.data,self.plan,self.controller
        if self.steady_start:
            t,x=self.steady_start
            mean_speed=(float(d.qpos[0])-x)/max(1e-8,float(d.time)-t)
        else:mean_speed=0.
        return {
            'mujoco_version':mj.__version__,
            'simulation_s':float(d.time),
            'step_length_m':p.step,'same_foot_stride_m':2*p.step,
            'swing_s':p.swing,'double_support_s':p.shift,
            'nominal_steady_speed_m_s':p.step/p.period,
            'measured_steady_speed_m_s':mean_speed,
            'minimum_steady_forward_speed_m_s':self.min_steady_speed if self.steady_start else 0.,
            'forward_displacement_m':float(d.qpos[0])-self.initial_x,
            'measured_touchdowns':len(self.touchdowns),'touchdowns':self.touchdowns,
            'peak_pelvis_pitch_deg':float(np.rad2deg(self.max_pitch)),
            'maximum_lateral_drift_m':self.max_lateral,
            'peak_joint_torques_Nm':self.max_torque.tolist(),
            'torque_limits_Nm':c.limit.tolist(),
            'saturated_timesteps':c.saturated,
            'maximum_joint_limit_penetration_deg':float(np.rad2deg(self.max_joint_violation)),
            'peak_lowest_foot_point_clearance_m':self.clearance_peak.tolist(),
            'maximum_loaded_foot_tracking_error_m':self.max_loaded_foot_error,
            'maximum_planned_pressure_center_violation_m':self.max_cop_violation,
            'maximum_planned_friction_ratio':self.max_friction_ratio,
            'non_foot_ground_contact':self.non_foot_contact,
            'pelvis_weld_active':bool(np.any(d.eq_active)),
            'external_forces_applied':False,
            'qpos_overwritten_during_dynamics':False,
            'warnings':[int(x.number) for x in d.warning],
            'scope':'Default planar flat-ground gait; disturbance and 3D balance robustness untested.',
        }


def live(sim,initial_view):
    import mujoco.viewer
    flags={'paused':False,'reset':False,'quit':False,'toggle_view':False}
    lock=threading.Lock()

    def key_callback(key):
        with lock:
            if key==32:flags['paused']=not flags['paused']
            elif key in (ord('R'),ord('r')):
                flags['reset']=True;flags['paused']=False
            elif key in (ord('S'),ord('s')):flags['toggle_view']=True
            elif key==256:flags['quit']=True

    def set_camera(viewer,mode):
        with viewer.lock():
            viewer.cam.type=mj.mjtCamera.mjCAMERA_FREE
            viewer.cam.azimuth=90 if mode=='side' else 115
            viewer.cam.elevation=0 if mode=='side' else -9
            viewer.cam.distance=2.7

    try:
        viewer=mujoco.viewer.launch_passive(sim.model,sim.data,key_callback=key_callback)
    except RuntimeError as exc:
        if sys.platform=='darwin':
            raise SystemExit('macOS 请使用 mjpython planar_walk_live.py 打开窗口。') from exc
        raise
    print('窗口已打开：Space 暂停/继续，R 重置，S 切换视角，Esc 关闭。',flush=True)
    mode=initial_view;set_camera(viewer,mode)
    previous=time.perf_counter();accumulator=0.
    try:
        while viewer.is_running():
            frame_start=time.perf_counter()
            elapsed=min(.10,frame_start-previous);previous=frame_start
            with lock:
                request=flags.copy()
                flags['reset']=False;flags['toggle_view']=False
            if request['quit']:break
            if request['toggle_view']:
                mode='oblique' if mode=='side' else 'side';set_camera(viewer,mode)
            if request['reset']:
                sim.reset();accumulator=0.;elapsed=0.
            if not request['paused']:
                accumulator+=elapsed
                try:
                    while accumulator>=sim.model.opt.timestep:
                        sim.step();accumulator-=sim.model.opt.timestep
                except RuntimeError as exc:
                    print(str(exc),flush=True)
                    with lock:flags['paused']=True
                    accumulator=0.
            else:accumulator=0.
            # Camera follows forward motion; physics remains in world coordinates.
            with viewer.lock():
                viewer.cam.lookat[:]=[sim.data.qpos[0]+.05,0,.8]
            viewer.sync()
            time.sleep(max(0.,1/60-(time.perf_counter()-frame_start)))
    finally:
        viewer.close()


def main():
    p=argparse.ArgumentParser(description='二维连续行走演示：单步 30 cm，稳定段约 0.395 m/s。')
    p.add_argument('--headless',action='store_true',help='只计算物理仿真，不打开窗口')
    p.add_argument('--steps',type=int,default=24,help='无界面核验的计划步数，默认 24；窗口模式持续运行')
    p.add_argument('--view',choices=['side','oblique'],default='oblique',help='初始观察视角')
    p.add_argument('--metrics',type=Path,help='可选：将验证指标写入指定 JSON 文件')
    args=p.parse_args()
    if args.steps<1:p.error('--steps 必须大于 0')
    if tuple(int(x) for x in mj.__version__.split('.')[:2])<(3,3):
        raise SystemExit('请升级依赖: python -m pip install --upgrade "mujoco>=3.3,<4" numpy')
    sim=Simulation()
    print('单步 0.30 m | 同侧完整步幅 0.60 m | 稳定段约 0.395 m/s | 正常 1 倍速',flush=True)
    if args.headless:
        end=sim.plan.stand+sim.plan.launch+args.steps*sim.plan.period
        while sim.data.time<end-1e-9:sim.step()
    else:
        live(sim,args.view)
    report=sim.report()
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    if args.metrics:
        args.metrics.parent.mkdir(parents=True,exist_ok=True)
        args.metrics.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
