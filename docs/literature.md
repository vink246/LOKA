# Literature behind this stack

What the repository actually runs, and which part of each paper is in the code.
Papers that explain the open turning and push problem are listed last. They are
not implemented.

The fast loop is `loka/control/`: a gait plan, a convex force MPC at 50 Hz, and
a whole-body torque QP at 500 Hz. The slow loop is `loka/agent/`: compressed
telemetry, an LLM, and a typed YAML scratchpad. The language model never sets
a foothold and never waits inside the control thread.

## Convex force MPC

| Paper | In the code |
|---|---|
| J. Di Carlo, P. M. Wensing, B. Katz, G. Bledt, S. Kim, *Dynamic Locomotion in the MIT Cheetah 3 Through Convex Model-Predictive Control*, IROS 2018 | This is `ConvexMPC` in `loka/control/mpc.py`. State \(x = [\theta, p, \omega, v, g] \in \mathbb{R}^{13}\), one condensed convex QP, friction pyramids, horizon \(6 \times 50\,\mathrm{ms}\). Decision variables are contact forces. Foot positions are inputs. |
| J.-P. Sleiman, F. Farshidian, M. V. Minniti, M. Hutter, *A Unified MPC Framework for Whole-Body Dynamic Locomotion and Manipulation*, IEEE TRO 2021, [arXiv:2103.00946](https://arxiv.org/abs/2103.00946) | The CoP-in-sole inequalities, so each foot is a surface rather than four independent points. The 12 mm ZMP inset lives on the gait reference, not in this box. We did not take their nonlinear centroidal program or the full joint kinematics inside the horizon. Contact pose along the horizon is the gait Bézier. |
| M. Y. Galliker et al., *Bipedal Locomotion with Nonlinear Model Predictive Control*, Humanoids 2022, [arXiv:2203.07429](https://arxiv.org/abs/2203.07429) | The lesson only: a 0.2–0.3 s force horizon works when a gait reference already carries the step. The solver here is still Di Carlo's QP. Not taken: ocs2, hybrid zero dynamics, or torque nonlinear MPC. That would replace the whole-body QP. |
| B. Stellato, G. Banjac, P. Goulart, A. Bemporad, S. Boyd, *OSQP: an operator splitting solver for quadratic programs*, Mathematical Programming Computation, 2020 | `loka/control/qp.py`. The sparsity pattern is fixed at setup so both QPs refactor once and only update numbers. |

## Whole-body QP

| Paper | In the code |
|---|---|
| D. Kim, J. Di Carlo, B. Katz, G. Bledt, S. Kim, *Highly Dynamic Quadruped Locomotion via Whole-Body Impulse Control and Model Predictive Control*, arXiv:1909.06586, 2019 | The split itself. The MPC publishes a force plan; the faster QP (`loka/control/wbc.py`) realises it with torques. Tasks are contact, base position, base orientation, posture, and swing. |
| A. Herzog, N. Rotella, S. Mason, F. Grimminger, S. Schaal, L. Righetti, *Momentum control with hierarchical inverse dynamics on a torque-controlled humanoid*, Autonomous Robots, 2016 | Contact, posture, and swing as costs on a torque-controlled humanoid at the WBC rate. Ours is one weighted QP, not their strict hierarchy. |
| `loka/control/wbc.py` (local choice, not a paper) | Contact is a cost, not a hard constraint. A hard "hold this point" row goes infeasible when a heel lands with leftover velocity. \(f = 0\) and a free-falling \(\ddot q\) remain feasible, so a bad contact change degrades instead of returning a garbage iterate. |

## ALIP stepping

| Paper | In the code |
|---|---|
| X. Xiong, A. D. Ames, *3-D Underactuated Bipedal Walking via H-LIP Based Gait Synthesis and Stepping Stabilization*, IEEE T-RO 2022, [arXiv:2101.09588](https://arxiv.org/abs/2101.09588) | `loka/control/alip.py` and `AlipStepFootholdPolicy` on `alip_footstep`. The state is \((x, L)\) about the stance contact, not CoM velocity. The G1 plant keeps the DCM chain and the convex MPC; the stepping law corrects the next foothold from the pre-impact error. |
| Y. Gong, J. Grizzle, *Zero Dynamics, Pendulum Models, and Angular Momentum in Bipedal Walking*, JDSMC 2022, [arXiv:2105.08170](https://arxiv.org/abs/2105.08170) | Why \(L\) about the contact is the right second state when the swing leg carries angular momentum. Not a separate controller. |

`legacy_dcm` does not call `alip.py`. Both stacks use the same convex MPC and whole-body QP.

## Gait

| Paper | In the code |
|---|---|
| J. Englsberger, C. Ott, M. A. Roa, A. Albu-Schäffer, G. Hirzinger, *Bipedal walking control based on capture point dynamics*, IROS 2011, and *Three-dimensional bipedal walking control based on divergent component of motion*, IROS 2013 | `loka/control/gait.py`. Backward DCM recursion from a terminal rest, ZMP moving across double support, CoM recovered from the DCM by \(\dot c = \omega(\xi - c)\). |
| J. Pratt, J. Carff, S. Drakunov, A. Goswami, *Capture Point: A Step toward Humanoid Push Recovery*, Humanoids 2006 | The next foothold takes a fraction of the full DCM-offset placement (`gait.capture_gain`, default 0.7, 1.0 is deadbeat) and is clamped. The error is the offset past the target foothold, not the end-of-step DCM itself: that DCM moves with the correction, so the old law settled at `k/(1+k)` of the error. Feedback may rescue a step and may not redesign the gait. |
| S. Kajita, F. Kanehiro, K. Kaneko, K. Fujiwara, K. Harada, K. Yokoi, H. Hirukawa, *Biped walking pattern generation by using preview control of zero-moment point*, ICRA 2003 | The LIP idea behind the 12 mm ZMP inset (`ZMP_INSET`): the reference ZMP sits inside the sole so the centre of pressure has spare travel. We do not run Kajita's preview controller. The CoM reference is the DCM, not the cart-table preview. |
| S. Kajita et al., *A realtime pattern generator for biped walking*, ICRA 2003 | Not the turn we run. They rotate the planning frame at a foot place and add a separate foot-orientation pattern. HRP-2L changed direction by up to about 0.34 rad per step. Our chain yaws by at most 0.08 rad per step and only while it is also stepping forward. See the turning section. |
| A. Herdt, H. Diedam, P.-B. Wieber, D. Dimitrov, K. Mombaur, M. Diehl, *Online walking motion generation with automatic footstep placement*, International Journal of Robotics Research, 2010 | Not used. Their linear MPC decides footstep positions. Here the chain is geometric (`speed × T_step` along the step yaw, crossed by `stance_width`) and the only online footstep change is the clamped DCM nudge. |
| Swing arc in `gait.py` | Local, not a cited generator. Horizontal motion is a smoothstep so the foot leaves and lands with zero horizontal speed. Vertical motion is a half sine. The WBC tracks that arc with acceleration feedforward; the gains only clean up the residual. Galliker is the reason the arc exists at all: a short force horizon cannot invent the swing. |

`gait_schedule_for_speed` is measured on this plant, not taken from a paper. Duty stays near 0.80 at a crawl because 0.65 pitches the robot over in about 3 s. The LLM may pin period, duty, and width; otherwise the schedule fills them from speed.

## Turning, as it exists today

The heading path is a local design on top of the DCM chain, not a paper method.
`gait.heading` is a goal. Each step yaws by at most `min(turn_rate × T_step, 0.12 rad)`.
Forward speed falls to 0.10 m/s while the heading error is large, and
`TURN_SETTLE` keeps that crawl until the foot yaw has been within 0.10 rad for
two steps and the measured speed is back near 0.10 m/s. That dwell is the
idea in `ProceduralMpcMotionManager` from
[wb_humanoid_mpc](https://github.com/manumerous/wb_humanoid_mpc) (BSD-3-Clause;
the gait-switch code itself is not copied — it latches a `static` config and
reads the command in the slow-down check). Measured speed never enters the
stride. Pelvis `yaw_ref` smoothsteps across the whole step, including single
support. The MPC tracks that yaw and yaw rate. The WBC tracks the same yaw and
sets hip yaw so a planted foot is not twisted as the pelvis turns. A +0.3 rad
heading at 0.20 m/s holds, and so do a 90° turn at 0.20 m/s and turn-in-place.
Notes and the bench are in `docs/walking.md`.

## Simulation and the robot

| Source | In the code |
|---|---|
| E. Todorov, T. Erez, Y. Tassa, *MuJoCo: A physics engine for model-based control*, IROS 2012 | The plant in `loka/sim.py`. The controller calls MuJoCo only for kinematics on its private belief model (`loka/control/robot.py`): Jacobians, bias forces, subtree centre of mass. `compute_torque(qpos, qvel)` does not step the simulator. |
| Unitree G1, 29-DoF MJCF in `models/g1/` | The embodiment. Sole half-size used by the CoP box is read off the contact sites: about 85 mm fore-aft and 30 mm laterally. Hip yaw range is ±2.76 rad; the turn limit in the gait is not that joint. |
| T. Howell, N. Gileadi, S. Tunyasuvunakool, K. Zakka, T. Erez, Y. Tassa, *Predictive Sampling: Real-time Behaviour Synthesis with MuJoCo*, arXiv:2212.00541, 2022 | The earlier walker on the `poc` branch, and the comparison point for turning. Predictive sampling can try a foot lift and a foot yaw because those are actions. This convex QP cannot: foot yaw is an input. We do not run MJPC on the G1 plant. |

## Orchestrator

The slow loop is specified in `docs/orchestrator.md` and `paper/sections/02_related_work.tex`.
These are the works the implementation actually follows. The paper's bibliography
lists others we looked at and did not build.

| Paper | In the code |
|---|---|
| W. Yu et al., *Language to Rewards for Robotic Skill Synthesis*, CoRL 2023 | The contrast. They emit reward code for MuJoCo MPC. We emit a typed YAML scratchpad (`Controller_Targets`, `Task_Targets`, `Error_Tracking`, `Model_Mutations`, `Listeners`) and reject code in the balance loop. |
| Z. Liu, A. Bahety, S. Song, *REFLECT: Summarizing Robot Experiences for Failure Explanation and Correction*, CoRL 2023 | The compressor idea: turn a stream into a short text the model can diagnose. Ours is online proprioception (tracked state, balance, motor load, full pose), not a post-mortem manipulation log. |
| Hey Robot! (LLM-personalized navigation MPC), ICRA 2025, as cited in `paper/sections/02_related_work.tex` | The authority to rewrite cost weights from language. Ours is narrower: an allowlist of friction and impedance paths. Locked QP costs stay put. |
| *Real-Time Anomaly Detection and Reactive Planning with LLMs* (AESOP), RSS 2024, as cited in the paper | The dual rate. Anything that has to happen in under 300 ms is classical. The LLM runs on a background thread. |
| G. Ji et al., *SayTap: Language to Quadrupedal Locomotion*, CoRL 2023 | The contrast on contacts. SayTap lets language set a foot-contact pattern. We expose `gait.*` and keep footholds and contact flags in `GaitScheduler`. |

Not built, and named so they are not mistaken for the stack: Eureka and Text2Reward (offline reward code), VLA policies, domain-randomization skill discovery, and an RL residual on joint torque. A per-step residual on the gait layer (foothold offset, swing-clock scale, optional yaw offset) is scoped in `docs/walking.md` and not trained.

## Turning and push recovery that this architecture can still absorb

These fit the current split. None of them is what the gait does for a large heading today.

| Paper | What it would change |
|---|---|
| Kajita et al., *A realtime pattern generator for biped walking*, ICRA 2003 | Turn-in-place as a footstep list. Forward speed stays zero. Each swing foot replants rotated. On HRP-2L the direction change was up to about 0.34 rad per step, with the body facing the step at mid-stance. Foot yaw is planned. The preview controller does not invent it. This stays inside `GaitScheduler`. The MPC and WBC already consume per-foot yaw and `yaw_ref`. |
| Englsberger DCM and Pratt capture point (already cited) | Push recovery by replanting. The correction is the offset law above. Turn-in-place holds with it. A larger disturbance still needs step timing, which was tried and ruled out. |
| R. J. Griffin, G. Wiedebach, S. Bertrand, A. Leonessa, J. Pratt, *Walking stabilization using step timing and location adjustment on the humanoid robot, Atlas*, IROS 2017, [arXiv:1703.00477](https://arxiv.org/abs/1703.00477) | The split the timing QP was built from: shortening the step handles errors along travel, moving the foot handles errors across it. The QP is in `gait.py` and switched off; see the Khadiv row. |
| Y. Ding, C. Khazoom, M. Chignoli, S. Kim, *Orientation-Aware Model Predictive Control with Footstep Adaptation for Dynamic Humanoid Walking*, arXiv:2205.15443, 2022 | The convex upgrade if the external foothold nudge is not enough. An augmented single rigid body keeps the QP, and the footstep location becomes a decision variable beside the forces, so a yaw disturbance can be answered by a step. A task-space QP still tracks the swing. Foot orientation stays a reference. This would replace "footholds are not decision variables" for the force layer only. It does not replace the WBC, and it still cannot discover foot yaw the way MuJoCo MPC can. |
| Z. Xie, Y. Wang, X. Luo, P. Arpenti, F. Ruggiero, B. Siciliano, *Three-dimensional variable center of mass height biped walking using a new model and nonlinear model predictive control* | The zero frictional moment point: yaw moment that would spin a planted foot is infeasible. Their nonlinear MPC refuses a 90° turn in one step and spreads it over several steps. We do not have a ZFMP constraint. The same fact is why pelvis yaw during single support, against one planted sole, rolls the G1. Their solver is a nonlinear program; we would take the constraint, not the solver. |
| M. Khadiv, A. Herzog, S. A. A. Moosavian, L. Righetti, *Walking control based on step timing adaptation*, IEEE TRO 2020 | Step duration beside the foothold, one 5-variable QP (`_step_adjust`, flag `STEP_TIMING`). With the duration fixed it is the offset foothold law. Left off: at every weight tried, a straight 0.20 m/s walk went backwards and pushes that used to be survived became falls. |
| Y. Chen and Q. Nguyen, *Adapting Gait Frequency for Posture-Regulating Humanoid Push-Recovery via Hierarchical Model Predictive Control*, ICRA 2025 | Cited in the paper as hierarchical push recovery. Not in this plant. Same moral as Khadiv: timing is a recovery input, not only foot position. |

## Stairs and terrain (terrain mode, `loka/control/terrain.py`, docs/LOKA.md Section 4.9)

| Source | What we take from it |
|---|---|
| J. Englsberger, C. Ott, A. Albu-Schäffer, *Three-dimensional bipedal walking control based on divergent component of motion*, IEEE TRO 2015, [doi](https://doi.org/10.1109/tro.2015.2405592) | The vertical reference point (foothold height plus g/ω²) lets the DCM recursion plan CoM height on stairs. Both terrain stacks use it (`DCM_3D`): the vertical channel with the same per-step recursion as xy. The classical stack also closes its balance loop on the DCM (stabilizer, `loka/control/stabilizer.py`). |
| J. Englsberger et al., *Trajectory generation for continuous leg forces during double support and heel-to-toe shift based on DCM*, IROS 2014, [pdf](https://elib.dlr.de/90257/1/IROS14_0508_FI-3.pdf) | Without toe-off the stretched rear knee limits stair height; basis of the trailing-foot toe-off both stacks use. The heel-to-toe VRP shift (closed-form DCM for a linearly moving VRP, 3 cm behind to 4 cm ahead of the sole centre) is on in the classical stack. In the heuristic stack it is off (`VRP_HEEL_TO_TOE`), because alone it lowered that stack's mean highest tread on 0.10 m stairs from 0.42 m to 0.26-0.37 m. |
| R. J. Griffin et al., *Straight-leg walking through underconstrained whole-body control*, ICRA 2018, [arXiv:1709.03660](https://arxiv.org/abs/1709.03660) | Atlas on 19.7 cm stairs with an ICP planner and a whole-body QP: toe-off gated on the capture point lying in the toe polygon, foot pitch left free, CoM raised during transfer. Swing 0.6 s and transfer 0.25 s in simulation, with swing time scaled by step length and height. We use their transfer in both stacks (our cadence gives 0.23 s; 0.2 s more let the CoM stall behind the upper foot). The classical stack scales the swing time with distance and rise (0.35 s + 0.6 s/m + 1.0 s/m, about 0.9 s for a two-tread swing). The heuristic stack uses a fixed 0.5 s, which did better there than 0.6 s. |
| R. J. Griffin et al., *Walking stabilization using step timing and location adjustment on the humanoid robot Atlas*, IROS 2017, [arXiv:1703.00477](https://arxiv.org/abs/1703.00477) | Step adjustment is part of IHMC's ICP stabilizer. In our classical stack the foothold correction across the stairs may reach 0.20 m, while along them the tread bounds it to 0.06 m. Without it, a two-tread swing let the DCM drift off the 6 cm sole and the classical stack reached 0.33 m. With it, the four-step flight succeeds 10/10 at 0.06 m, 9/10 at 0.07 m (the stair scenes' riser) and 2/10 at 0.10 m (4/10 there before the touchdown handling for uncertain treads). Our capture prediction keeps the support VRP fixed while the plan moves it heel to toe. Making it consistent lowered successes from 21/30 to 6/30, so the mismatch is kept and documented. |
| S. Kajita et al., *Biped walking stabilization based on linear inverted pendulum tracking*, IROS 2010 | DCM/ZMP feedback around a LIPM plan, the stabilizer layer of the classical stack. Our version tracks the DCM with a desired CMP (gain 3 s⁻¹) and turns it into a net force and moment for the wrench distribution. |
| isri-aist/BaselineWalkingController (mc_rtc), [code](https://github.com/isri-aist/BaselineWalkingController) | An open reference implementation of the classical stack: LIPM/DCM planning, DCM-to-ZMP feedback, wrench distribution, foot damping (Kajita 2010; Caron 2019), with a stair-walking demo on JVRC1. Our `loka/control/stabilizer.py` follows the same split. We leave out foot damping because the G1 is torque controlled here and has no foot force sensors. |
| wei-hsuan-cheng/legged_robot_mpc_controller, [code](https://github.com/wei-hsuan-cheng/legged_robot_mpc_controller) | ROS 2 with OCS2: whole-body inverse-dynamics and centroidal MPC for the G1 in MuJoCo, after manumerous/wb_humanoid_mpc. It has an optional G1 stair-climbing planner config (base 0.70 m above the support, footholds 0.115 m to the side). It is the closest public G1 model-based code we found; not used, being a different and heavier stack. |
| A. W. Winkler et al., *Gait and trajectory optimization for legged systems through phase-based end-effector parameterization* (TOWR), RA-L 2018, [doi](https://doi.org/10.1109/LRA.2018.2798285), [code](https://github.com/ethz-adrl/towr) | Considered and not used. It optimizes body motion, footholds, forces and step timing over a height map with a single-rigid-body model. Its feet are points with no CoP or ankle torque, and its reach model is a box. The G1's binding constraints are its 6 cm sole and leg reach, so its plans would need a humanoid contact model first. |
| D. Kim et al., *Highly dynamic quadruped locomotion via whole-body impulse control and model predictive control*, arXiv 2019, [arXiv:1909.06586](https://arxiv.org/abs/1909.06586) | WBIC keeps the MPC's reaction forces and only lets the WBC deviate from them slightly. With our flat-ground force weight the WBC re-solved the distribution and unloaded the trailing foot on every step-up. In terrain mode the WBC tracks the planned forces 100 times harder, whether they come from the MPC (heuristic) or the stabilizer (classical). That alone took the oracle curb from 0/5 to 5/5 at 0.04-0.10 m. |
| S. Caron et al., *Stair climbing stabilization of the HRP-4 humanoid robot using whole-body admittance control*, ICRA 2019, [page](https://scaron.info/publications/icra-2019.html) | Dynamic LIPM-MPC stair climbing (18.5 cm) with QP wrench distribution; dynamic, not quasi-static. Our classical stack's wrench distribution (net force and moment about the CoM spread over the sole corners inside friction pyramids) follows it. We leave out its foot damping (admittance) layer. |
| *Humanoid motion generation in a world of stairs*, Robotics and Autonomous Systems 2023, [doi](https://doi.org/10.1016/j.robot.2023.104495) | 3D IS-MPC with a constant-η variable-height pendulum over an elevation map: an alternative to the VRP for the CoM-height plan. |
| Belvedere et al., *Joint-Level IS-MPC: a Whole-Body MPC with Centroidal Feasibility for Humanoid Locomotion*, 2024, [pdf](https://iris.uniroma1.it/retrieve/63e2ef5f-719b-4611-8b11-2863938041dd/Belvedere_postprint_Joint-Level_2024.pdf) | Joint limits matter for harder gaits. Both terrain stacks use soft velocity dampers on the leg joints. Hard joint-range rows in a separate terrain-mode WBC are built (`JOINT_LIMIT_ROWS`) and off: on the heuristic stack they lowered the stair result from 0.42 m to 0.36 m. |
| A. Celerier et al., TMECH 2025, [pdf](https://hal.science/hal-04922493v3/file/celerier2025tmech-1.pdf); B. Faverjon and P. Tournassoud, ICRA 1987 (velocity damper) | Second-order velocity damper as acceleration bounds near joint limits: the form our soft dampers take, and the bound used by the optional hard rows. |
| Hierarchical reduced-order MPC on the G1, Humanoids 2025, [doi](https://doi.org/10.1109/humanoids65713.2025.11203156); RL stair policies on the G1 ([TUC thesis](https://doi.org/10.26233/heallink.tuc.105948), [arXiv:2510.14947](https://doi.org/10.48550/arxiv.2510.14947)) | The G1 hardware climbs stairs under learned control, and walks varied terrain under model-based control, so stairs are a planning problem for this stack, not a hardware limit. |
| Quasi-static stepping (ASIMO-era) | Tried and turned off (`QUASI_STATIC_STAIRS`): a 6 cm sole cannot hold the CoM through a long single support. |
| Tread-by-tread footstep plans (one foot per tread, as on Atlas and HRP-4; or step-to) | The classical stack uses step-over, with distance-scaled swing time and lateral step adjustment, and climbs with it. It is skipped while the walk is stopping, so a goal on a tread is not overshot. In the heuristic stack it is off (`STAIR_TREAD_STEPS`, `STAIR_GAIT`): with that stack's fixed 0.5 s swing, every two-tread, two-riser swing (0.6 m and 0.2 m) came out too fast, and step-to stalled on its zero-progress joining step. Snapping the cruise stride onto treads did better there (0.42 m against 0.21 m and 0.13 m). |
| A. Criminisi, I. Reid and A. Zisserman, *Single view metrology*, IJCV 40(2), 2000 | Heights measured from one image given the camera geometry. The orchestrator's prompt applies the simplest case to stairs: the bottom edge and the nosing of a riser are the same distance ahead, so with the camera height and pitch their two image rows give the riser height (docs/LOKA.md Section 4.9.4). With the G1 head camera one row is about 0.6 cm of riser at 0.7 to 1.6 m. |
| A. De Luca and R. Mattone, ICRA 2005; S. Haddadin et al., IEEE TRO 2017; F. Flacco et al., Humanoids 2016 | Residual-based contact estimation from joint torques. `FootLoadEstimator` fits each foot's six-axis wrench to the residual of that leg's six rows of the equation of motion: belief inverse dynamics including rotor armature, minus motor-current torque and passive torque. Rows of joints resting on a stop are dropped. Both stacks use it for contact and touchdown sensing; the runtime uses it for the effort residual. |

---

## Cited works for the IROS paper

Companion digest for the conference rewrite. Roles: `contrast` (differentiate), `build-on` (cite as foundation), `baseline` (eval), `tooling` (solver/sim/stats).

| Work | Venue | Gist | Role |
|---|---|---|---|
| J. Di Carlo et al., *Dynamic locomotion in the MIT Cheetah 3 through convex MPC* | IROS 2018 | Condensed convex force MPC over a single rigid body. | `build-on` — our 50 Hz centroidal MPC. |
| D. Kim et al., *Highly dynamic quadruped locomotion via WBIC + MPC* | arXiv 2019 | Split: MPC forces, faster WBC torques. | `build-on` — our 500 Hz whole-body QP. |
| A. Herzog et al., *Momentum control with hierarchical inverse dynamics* | Auton. Robots 2016 | Contact / posture / swing on a torque humanoid. | `build-on` — WBC task set (we use one weighted QP). |
| J. Englsberger et al., *Capture point / DCM walking* | IROS 2011/2013; TRO 2015 | DCM recursion and 3D vertical reference. | `build-on` — gait planner / terrain VRP. |
| J. Pratt et al., *Capture point* | Humanoids 2006 | Next-step capture placement. | `build-on` — clamped foothold nudge. |
| R. Featherstone, *Rigid Body Dynamics Algorithms* | Springer 2008 | Recursive Newton–Euler / articulated-body algorithms. | `build-on` — belief inverse dynamics for residuals. |
| A. De Luca & R. Mattone; S. Haddadin et al.; F. Flacco et al. | ICRA 2005; TRO 2017; Humanoids 2016 | Residual-based collision / contact estimation. | `build-on` — effort residual used for *model* mismatch, not only collisions. |
| J. L. Bentley & A. C.-C. Yao, *Unbounded searching* | IPL 1976 | Expanding bracket then binary search. | `build-on` — belief-parameter identification. |
| J. Wei et al., *Chain-of-thought*; S. Yao et al., *ReAct*; M. Nye et al., *Scratchpads* | NeurIPS 2022; ICLR 2023; arXiv 2021 | Elicit multi-step reasoning and intermediate state. | `build-on` — orchestrator CoT / persistent plan. |
| R. Sinha et al., *AESOP* | RSS 2024 | Fast anomaly detector → slow LLM; MPC keeps the plant safe during latency (quadrotor / AV). | `contrast` — we diagnose via inverse-dynamics residuals and edit *belief* while walking, not cached fallback plans. |
| D. Martinez-Baselga et al., *Hey Robot!* | ICRA 2025 | LLM rewrites wheeled-navigation MPC *cost weights*. | `contrast` — we forbid cost edits; we edit physical belief (mass/CoM/gear/friction) under bipedal balance. |
| Y. Tang et al., *SayTap* | CoRL 2023 | Language → contact-pattern interface into an RL quadruped controller. | `contrast` — we keep a model-based plant; LLM never invents footholds. |
| J. Liang et al., *Code as Policies* | ICRA 2023 | LLM emits executable robot programs. | `contrast` — typed YAML scratchpad only; free code is a stability hazard for bipeds. |
| W. Yu et al., *Language to Rewards*; Y. J. Ma et al., *Eureka* | CoRL 2023; ICLR 2024 | LLM writes reward / cost *code* (often offline). | `contrast` — no code path; online typed edits. |
| Z. Liu et al., *REFLECT* | CoRL 2023 | Summarize robot logs for failure explanation (manipulation, often post-mortem). | `contrast` / light `build-on` — online proprioceptive compressor, not offline log summary. |
| J. Tobin et al.; X. B. Peng et al.; N. Rudin et al.; I. Radosavovic et al. | IROS/ICRA/CoRL/SciRo | Domain randomisation / parallel RL / real humanoid RL. | `contrast` + `baseline` framing — robustness locked in at train time; we claim complementary zero-shot repair. |
| M. J. Kim et al., *OpenVLA*; NVIDIA et al., *GR00T N1* | CoRL 2024; arXiv 2025 | Vision-language-action / humanoid foundation models. | `contrast` — we keep the foundation model *out* of the torque loop. |
| Unitree `unitree_rl_lab` | GitHub | Open RL locomotion for Unitree robots including G1. | `baseline` — flat goto_goal / stand_push comparison. |
| E. Todorov et al., *MuJoCo*; Unitree G1 | IROS 2012; product | Physics plant and embodiment. | `tooling` / platform. |
| B. Stellato et al., *OSQP* | MPC 2020 | Operator-splitting QP solver. | `tooling` — MPC and WBC QPs. |
| E. B. Wilson, *Probable inference…* | JASA 1927 | Score intervals for binomial proportions. | `tooling` — success-rate intervals when reported. |

