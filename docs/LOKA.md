# LOKA: LLM-Orchestrated Kinematic Adaptation for Humanoid Locomotion

**Working methodology document.** This is the long-form source for the Methodology section of the paper in `paper/`. It is deliberately more detailed than the paper will be. The paper version should keep the structure and equations and drop most of the numeric detail, which is kept here so that every claim in the paper can be traced to the implementation.

**Scope of this revision:** motivation, methodology (architecture, low-level controller including classical / WBTO terrain stacks, anomaly detector, telemetry compressor, orchestrator, scratchpad, belief search), experimental setup, ablation results with qualitative analysis of orchestrator reasoning logs, and the assembled December 2026 G1 master evaluation (flat Nov 12 + vision refreshes). Cleaned December 2026 against the live code under `loka/`.

**Source of truth:** the implementation as of early December 2026, in its default flat configuration (Unitree G1, 29 actuated degrees of freedom, MuJoCo plant, convex-MPC + whole-body-QP stack with DCM footholds; `TERRAIN_STACK=classical` on flat ground). Complex terrain can optionally hand control to a Crocoddyl whole-body FDDP stack (`TERRAIN_STACK=auto` or `wbto`; Section 4.9.7). Navigation scenes include an abstract room and an MP3D-matched photoreal room. Where earlier project notes (`docs/orchestrator.md`, `docs/walking.md`) or the paper draft disagree with the implementation, this document follows the implementation; author notes are in Section 14.

---

## 1. Motivation

### 1.1 Robust humanoid locomotion and its current trade-off

Humanoid robots are built to operate in environments designed for people, and locomotion is the capability on which every other task depends. Walking in such environments means coping with conditions that the designer of the controller did not anticipate: a payload of unknown mass strapped to the torso, an actuator that has lost part of its strength, a floor that is more slippery than the one the gait was tuned on, an obstacle in the path, or a new goal given in natural language. Existing approaches handle these conditions in four broad ways, and each pays for its robustness in a different currency.

**Model-based control.** Classical humanoid controllers plan footsteps and centre-of-mass motion on reduced models such as the zero-moment point and the divergent component of motion [1], [2], [3], and track them with model-predictive and whole-body optimisation over the robot's rigid-body dynamics [4], [5], [6], [7]. These controllers need no training data, enforce contact and actuation constraints explicitly, and are interpretable: every decision can be traced to a cost, a constraint or a model parameter. Their weakness is the model itself. Their stability margins are derived for the model they were given, and a mismatch between that model and the robot, such as an unmodelled payload, a weakened motor or a wrong friction assumption, degrades performance or causes a fall. Inertial parameters can be identified offline from dedicated excitation experiments [8], [9], and state estimators and contact detectors can compensate for slippage and uneven contact [10], [11], but deciding *which* part of the model has become wrong while the robot is in use, and changing it, is in practice left to a human engineer. Model-based controllers are therefore precise but brittle outside the conditions for which they were built.

**Reinforcement learning with domain randomisation.** Learned locomotion policies obtain robustness by training in simulation over randomised dynamics, so that the policy is exposed during training to the variations it will meet at deployment [12], [13]. This approach has produced robust and agile legged and humanoid locomotion on real hardware [14], [15], [16], [17], and massively parallel simulation has reduced training to minutes or hours per policy [18]. The robustness, however, is bounded by the randomisation the designer chose: a perturbation outside the training distribution is not handled, and the gap between simulation and the real robot remains an open problem [19]. Each new robot, task or class of perturbation requires reward design, a new training run and validation, and the resulting policy is a black box that cannot be told, after the fact, what has changed about the world.

**Vision-language-action models.** Vision-language-action (VLA) models fine-tune large pretrained vision-language models to output robot actions directly, transferring web-scale knowledge to robot control [20], [21], [22]. Recent humanoid foundation models pair a slow vision-language module with a fast learned motor policy [23]. These models generalise across instructions and scenes, but they require large robot datasets, substantial post-training for every embodiment, and, for whole-body balance, a learned low-level controller that inherits the limitations of the previous paragraph.

**Language-model agents.** A fourth line of work keeps the foundation model frozen and uses it as a planner or programmer on top of a library of skills [24], [25], [26], [27], [28], or as an author of a policy interface, a reward or a cost for a lower-level controller [29], [30], [31]. These systems need no robot-specific training of the language model, but the skills they compose are fixed: when a skill fails because the robot or the environment has changed, the agent can choose another skill but cannot repair the one that failed. As discussed in Section 2.1, most of them also target platforms that remain safe while the model is thinking, which a walking humanoid is not.

In short, existing approaches to robust humanoid locomotion are either brittle outside their design conditions or obtain robustness through large amounts of training that does not transfer to a new robot, task or perturbation.

### 1.2 Foundation models as a source of general reasoning

Large language and vision-language models trained on internet-scale data now display broad, general-purpose reasoning that is available without task-specific training [32], [33]. Elicited through prompting alone, they can decompose problems step by step [34], interleave reasoning with actions [35], and keep an explicit working memory of intermediate results [36]. Robotics work has shown that, without fine-tuning, such models can describe and explain robot failures [37], [38], write reward functions and cost weights for controllers [31], [39], [30], and plan multi-step tasks from natural-language goals [24], [26].

These are precisely the abilities that the human engineer contributes when a model-based controller stops fitting its robot: describing what has changed in the robot or its environment ("the torso is heavier than the model believes", "the floor is slippery", "there is a chair in the way"), planning what to do about it, and configuring the controller's goals and parameters accordingly. The premise of this work is that foundation models are now capable enough to play that role. If they can, a model-based controller, which needs no training, can be made robust to conditions outside its design envelope by a foundation model, which also needs no training, without any reinforcement learning, post-training or fine-tuning.

Two obstacles stand in the way. First, timing: a foundation model answers in seconds, whereas a humanoid's balance must be corrected every few milliseconds, so the model can never be in the balance loop. Second, grounding: the model cannot observe forces, torques and contact states directly, and an unconstrained model that rewrites a balance controller can destabilise it.

### 1.3 LOKA

We introduce LOKA (LLM-Orchestrated Kinematic Adaptation), a hybrid neuro-symbolic, dual-rate (slow–fast) controller for humanoid locomotion that exploits the general knowledge of foundation models to make a humanoid robust to changes in itself and its environment, without any additional training of either the controller or the model.

The *fast* part of LOKA is symbolic: a model-based locomotion controller with an explicit physical model, explicit constraints and explicit task parameters, which keeps the robot balanced at the control rate and never waits for the slow part (Section 4). The *slow* part is neural: an off-the-shelf language or vision-language model that is called only when needed, reasons about the situation, and acts on the fast part solely by editing its task targets, its gait parameters and its internal physical model through a narrow, typed interface (Sections 7 and 8). The division mirrors the distinction between fast, automatic and slow, deliberative processing in human cognition [40], and follows the neuro-symbolic principle of combining learned, general-purpose reasoning with explicit, verifiable structure [41]. Between the two parts, LOKA adds the components that resolve the timing and grounding obstacles: an anomaly detector that recognises, in terms of forces, when the controller's model no longer fits the robot (Section 5); a compressor that turns the robot's high-rate state into a short report that a language model can reason about (Section 6); an orchestrator that is invoked asynchronously and schedules its own next invocation (Section 7); and a search routine that turns the model's qualitative diagnosis into an identified physical parameter (Section 9).

With this structure, LOKA allows a humanoid to walk to goals, navigate around obstacles, and recover from model errors such as added payloads, weakened actuators and low-friction floors. Our claim, evaluated against the same model-based controller without LOKA and against an open-source reinforcement-learning locomotion policy for the same robot [42], is that this robustness is comparable to that of existing methods while requiring no reinforcement learning, post-training or fine-tuning.

---

## 2. Overview

### 2.1 Problem setting

A humanoid robot is a floating-base, underactuated system whose support polygon is a pair of soles roughly 0.17 m long and 0.06 m wide. Balance has to be maintained continuously on a millisecond timescale: the centre of pressure can only move within the soles, and while walking the robot spends most of every step on one foot. Any component that is in the balance loop must therefore answer within one control period (2 ms in our system).

Large language models (LLMs) and vision-language models (VLMs) answer in seconds. In our own logs the wall-clock round trip of one orchestrator call ranges from roughly 2 s to 11 s. A language model can therefore never be in the balance loop of a humanoid. This is the main reason why most work that places a language model in a robot's control stack targets platforms that remain safe while the model is thinking: manipulators and mobile bases that can simply stop [24], [25], [26], [27], or legged systems driven by a learned policy whose interface the model writes [29]. Work that lets a language model modify the parameters of a model-based controller has so far addressed navigation cost weights for wheeled robots [30] and reward code for a sampling-based predictive controller [31]. Runtime anomaly detection followed by slow language-model reasoning, with a model-predictive fallback that keeps the system safe in the meantime, has been demonstrated by AESOP [37]; turning robot logs into language summaries for failure explanation has been demonstrated by REFLECT [38], offline and for manipulation. Humanoid agents that use a VLM as a high-level planner compose learned skills rather than adapting a model-based controller [28].

LOKA addresses a different question: **while a dynamically unstable humanoid keeps walking under a classical, certified model-based controller, can a language model detect that the controller's internal model or task no longer fits the world, decide what to change, and change it through a narrow, typed interface, without ever blocking the controller?**

### 2.2 Design principles

The architecture follows six principles. Each is enforced by the implementation rather than by prompting alone.

1. **The fast loop never waits.** Balance, footstep placement and contact scheduling run at 50 to 500 Hz and never block on the language model. The language model runs on a background thread, and its output is applied between two control ticks.
2. **A typed, bounded interface instead of code.** The language model writes a structured YAML document (the *scratchpad*), never executable code, footholds, contact schedules or optimisation costs. Every field it may write is enumerated, typed and clamped to a band in which the controller is known to remain stable.
3. **Plant and belief are separate.** The controller plans with its own private copy of the robot model (its *belief*). Faults are applied only to the physical plant and are never revealed to the language model. LOKA can only change the belief, and must infer the fault from its consequences.
4. **Diagnose from dynamic consistency, not tracking error.** The anomaly detector compares measured generalised forces with the forces the belief model predicts for the measured motion. A correct model explains any motion, including intentional crouching, leaning and walking, so the detector responds to model error rather than to commanded behaviour, and it responds before the error has become a kinematic deviation.
5. **The language model decides what to identify; a deterministic routine decides the number.** The language model chooses which physical parameter is wrong (for example, the mass of the torso). A closed-loop search driven by the same residual finds its value.
6. **Self-scheduled attention and persistent intent.** The language model decides when it next wants to be called (through *listeners*) and keeps its own editable plan, which survives after the conversation that produced it has scrolled out of its context window.

### 2.3 Architecture overview

LOKA has five components (Fig. 1).

1. **Low-level model-based locomotion controller.** A gait planner based on the divergent component of motion (DCM), a centroidal convex model-predictive controller (MPC) and a whole-body quadratic-programming controller (WBC). It turns joint positions and velocities into 29 joint torques. This component is adapted from prior work (Section 4); everything else is new.
2. **Anomaly detector.** Runs at the control rate. It computes three signals: the *effort bias* (a model-consistency residual expressed per actuator), the *motor deficit* (commanded minus delivered actuator torque) and the *stance slip* (planar translation of a fully planted foot). A persistent excursion of any of them opens a failure episode and invokes the orchestrator.
3. **Telemetry compressor.** Turns the last two seconds of high-rate state into a compact, labelled text report (full state with nested progress, effort residuals, terrain proprioceptive events, and MPC state cost), together with the controller's live tunables, the current belief and the mission context.
4. **High-level LLM/VLM orchestrator.** An API-hosted language model, optionally given an egocentric camera image, invoked asynchronously by the anomaly detector, by its own listeners, by operator directives, or by a periodic heartbeat. It replies with a scratchpad.
5. **Editable scratchpad for belief state and planning.** The typed, persistent state that the orchestrator edits: task targets, gait policy, belief-parameter searches, the internal model, wake-up listeners, and the self-assigned plan. A deterministic *belief-search executor* (Section 9) turns queued searches into identified model parameters.

```
   operator text ──► locked mission directives
                                   │
     ┌─────────────────────────────┼─────────────────── slow loop (event-driven, seconds) ─┐
     │                             ▼                                                        │
     │   telemetry ──► Telemetry Compressor ──► Orchestrator (LLM/VLM, background thread)  │
     │   buffer (2 s)        ▲                         │                                    │
     │                       │                         ▼                                    │
     │   Anomaly Detector ───┘ trigger          YAML Scratchpad ──► typed apply + clamps    │
     │   (bias, motor, slip)   listeners ◄──────────── │ ──► belief-search executor         │
     │          ▲              heartbeat               │                                    │
     └──────────┼──────────────────────────────────────┼────────────────────────────────────┘
                │                                      ▼  applied between two ticks
     ┌──────────┼─────────────────────────── fast loop (500 Hz) ────────────────────────────┐
     │  measured forces                 belief model ◄─ mass / CoM / friction / gear         │
     │          │                       task targets, gait policy                           │
     │   plant (MuJoCo) ◄── torques ── WBC (500 Hz) ◄── MPC (50 Hz) ◄── gait / DCM (500 Hz) │
     └──────────────────────────────────────────────────────────────────────────────────────┘
```

*Fig. 1. LOKA's dual-rate architecture. Solid paths in the lower box run every control tick; the upper box runs only when an event invokes the orchestrator.*

| Component | Rate | Latency budget | Blocks control? |
|---|---|---|---|
| Whole-body QP | 500 Hz | < 2 ms | is the control loop |
| Gait planner (DCM, footholds, swing) | 500 Hz | < 2 ms | is the control loop |
| Centroidal convex MPC | 50 Hz (every 10th tick) | < 2 ms | is the control loop |
| Anomaly detector | 500 Hz, 0.2 to 1.5 s windows | negligible | no |
| Belief-search executor | 500 Hz, probes every 0.4 to 1.7 s | negligible | no |
| Telemetry compressor | per orchestrator call | milliseconds | no |
| Orchestrator | event-driven; at most one call in flight; ≥ 2 s between applied edits; heartbeat every 15 s | 2 to 11 s observed | never |

**Implementation map (entry points and packages).** Interactive / scripted runs: `python -m loka.run_loka`. Evaluation harness: `python -m loka.run_eval` with YAMLs under `loka/config/` (`eval_master.yaml`, `eval_master_vision*.yaml`, `eval_ablations.yaml`, …). Flat stacks (`--stack`): `legacy_dcm` (default) or `alip_footstep` (`loka/control/stacks.py`). Terrain stacks (`--terrain-stack` / `TERRAIN_STACK`): `classical` | `heuristic` | `auto` | `wbto` (`loka/control/terrain.py`, `loka/control/wbto/`). Orchestrator package: `loka/agent/` (`runtime.py`, `anomaly.py`, `compress.py`, `raw_telemetry.py`, `apply.py`, `belief_search.py`, `reply_parse.py`, `llm.py`, …). Ablation knobs live in `loka/config/loka_ablations.yaml` and `loka/agent/ablations.py`. Sibling notes in `docs/orchestrator.md` and `docs/walking.md` are older working notes; prefer this document when they conflict.

### 2.4 Contributions

The low-level controller is an engineering adaptation of established methods (Section 4) and is not claimed as a contribution. The contributions are:

1. **An effort-residual anomaly detector for humanoids** that compares measured generalised forces against the inverse dynamics of the controller's own belief model, resolves the unactuated floating-base part of the residual through the contact Jacobian into actuator space, and combines it with a motor-deficit and a stance-slip signal. It is insensitive to intentional motion and sensitive to model error, and every quantity it uses is available on hardware (Section 5.7).
2. **A telemetry compressor** that renders this residual, the robot's full state (with nested progress toward a goal), the decomposed MPC cost, and proprioceptive terrain events into a short labelled report tailored to an LLM (Section 6).
3. **An asynchronous orchestrator for a dynamically unstable robot**, with four invocation sources (anomaly, operator directive, self-armed listener, heartbeat), bounded multi-turn failure episodes, and a reply that is applied between two control ticks (Section 7).
4. **A typed scratchpad that exposes both task-level parameters and the controller's internal model** at fine granularity: individual gait-policy knobs and task targets on one side, and the mass, centre of mass, friction and actuator strength of named bodies, surfaces and motors on the other, together with self-authored listeners and a persistent plan (Section 8).
5. **Language-directed, residual-driven belief identification**: the language model selects the parameter, and an unbounded bracketing search on the same residual identifies its value while the robot stands in a stabilising gait (Section 9).

To our knowledge, no prior work exposes both the low-level controller's task parameters and its internal physical model to a language model at this granularity, and no prior work evaluates LLM orchestration of a model-based controller on humanoid locomotion.

---

## 3. Notation

| Symbol | Meaning |
|---|---|
| $q \in \mathbb{R}^{36}$, $\dot q \in \mathbb{R}^{35}$ | Generalised position (floating base as position + quaternion, 29 joints) and velocity |
| $S$ | Selection matrix of the 29 actuated coordinates; subscripts $b$ and $a$ denote the 6 floating-base and 29 actuated rows |
| $M(q)$, $h(q,\dot q)$ | Joint-space inertia matrix and bias force (gravity, Coriolis, centrifugal) |
| $\hat M$, $\hat h$, $\hat m$ | The same quantities evaluated on the controller's belief model |
| $r_i$, $J_c$ | Position of sole point $i$ (four per foot, eight in total) and the stacked contact Jacobian ($24 \times 35$) |
| $f \in \mathbb{R}^{24}$ | Contact forces at the eight sole points |
| $\tau \in \mathbb{R}^{29}$, $u \in \mathbb{R}^{29}$ | Joint torque, and actuator command |
| $c$, $\dot c$ | Centre of mass (CoM) position and velocity |
| $\Theta = (\phi, \theta, \psi)$, $\omega$ | Torso roll, pitch, yaw, and angular velocity |
| $z_0$, $\omega_0 = \sqrt{g / z_0}$ | CoM height above the sole plane and linear-inverted-pendulum natural frequency |
| $\xi = c + \dot c / \omega_0$ | Horizontal divergent component of motion (DCM) |
| $p$ | Zero-moment-point (ZMP) reference |
| $T$, $T_{ss}$, $T_{ds}$ | Step duration, single-support and double-support durations |
| $\Delta t$ | MPC discretisation step (50 ms); control period 2 ms |

---

## 4. Low-Level Model-Based Locomotion Controller

### 4.1 Structure and rates

The low-level controller follows the MPC + whole-body control split introduced for the MIT Cheetah 3 and Mini Cheetah by Di Carlo et al. [4] and Kim et al. [43]: a centroidal convex MPC plans contact forces over a short horizon at a low rate, and a whole-body controller realises those forces with joint torques at a high rate. We adapt it to a humanoid by (i) replacing point feet with four contact points per sole and constraining the centre of pressure to the physical sole, following Sleiman et al. [5]; (ii) placing a DCM-based gait planner [2], [3] in front of the MPC that supplies the footstep plan, the contact schedule, the CoM reference and the swing trajectories, so that a short force horizon suffices, as argued by Galliker et al. [44]; and (iii) closing the stepping loop with a capture-point foothold correction [45]. The plant is the 29-degree-of-freedom Unitree G1 [46] simulated in MuJoCo [47] with a 1 ms physics step.

| Layer | Rate | Input | Output |
|---|---|---|---|
| Gait planner | 500 Hz | measured CoM, feet, angular momentum; gait policy | contact schedule; CoM, DCM and yaw references; swing-foot position, velocity and acceleration; horizon preview of contacts and footholds |
| Centroidal convex MPC | 50 Hz | centroidal state; references; preview | contact forces for the eight sole points |
| Whole-body QP | 500 Hz | full state; belief dynamics; MPC forces; task-space targets | joint accelerations, contact forces and 29 joint torques |

The controller is a pure function from measured state $(q, \dot q)$ to torques. It does not step the simulator and does not read the plant's physical parameters; it evaluates kinematics and dynamics only on its belief model (Section 4.2). The same object can therefore drive hardware through a state estimator without modification.

Both QPs are solved with OSQP [48]. The sparsity pattern of each problem is fixed at start-up, so each control tick only updates numerical values and never re-instantiates the solver. This is also what makes live parameter edits from the orchestrator safe (Section 7.5). Both use warm starting, a tolerance of $10^{-4}$ and at most 200 iterations. A failed or non-finite solve returns the previous solution; if the MPC's forces are still non-finite, it falls back to an even split of body weight over the eight sole points. Failures are counted and reported.

### 4.2 Plant model and belief model

The controller holds its own rigid-body model of the robot, separate from the simulated plant. All masses, inertias, centres of mass, friction coefficients and actuator gear ratios the controller uses are read from this *belief model*. Faults are injected only into the plant model (for example, an added payload or a weakened knee motor), and the belief model is unaffected until the orchestrator changes it. Every control tick, the belief is rebuilt from the nominal robot description plus the list of accepted belief edits, so belief edits are absolute values rather than increments and cannot drift.

### 4.3 Gait planner

The gait planner decides which feet are on the ground, where the next feet will land, and where the CoM should be. Its geometry is classical and is not exposed to the language model; the language model only sets the high-level policy parameters listed in Section 4.8.

**Gait cycle and modes.** A gait cycle of period $T_{cyc}$ contains two steps of duration $T = T_{cyc}/2$. Each leg swings for $(1-\delta)T_{cyc}$, where $\delta$ is the duty factor, leaving $(\delta - \tfrac12)T_{cyc}$ of double support on either side of each swing. Four modes are available: *stand* (both feet planted, stationary reference), *walk*, *tread* (stepping in place), and *limp* (a conservative preset with a long cycle, a high duty factor, low swing clearance and a capped speed).

**Footstep chain.** Footholds form a chain anchored at the current support foot and previewed five steps ahead. Each link advances the chain's centre line by $v T$ along the yaw of that step, where $v$ is the commanded speed, and places the foot half the stance width to its side. Because the chain is re-anchored to the actual support foot at every step but each link is exactly one commanded stride, the plan's velocity equals the commanded velocity by construction, while its footholds are always reachable from where the robot actually stands. Each step may yaw toward the commanded heading by at most $\min(\dot\psi_{max} T,\ 0.12\ \text{rad})$, where $\dot\psi_{max}$ is the turn-rate parameter. Below 0.02 m/s a heading change becomes a turn on the spot: the centre of the footprint is latched and each foot is placed at the lateral offset rotated to the new yaw, with a small, capped velocity reference that returns the CoM to the latched centre.

**DCM reference.** The CoM reference is derived from the footstep chain with Englsberger's backward DCM recursion [2], [3]. The chain is assumed to come to rest on its last previewed step; the DCM at the end of each step is then computed backward,
$$
\xi^{eos}_{k-1} = p_k + \left(\xi^{eos}_k - p_k\right) e^{-\omega_0 T},
$$
and within the current step $k$,
$$
\xi_{ref}(t) = p(t) + \left(\xi^{eos}_k - p(t)\right) e^{\omega_0 (t - T)}.
$$
The influence of the terminal assumption on the current step decays by $e^{-\omega_0 T} \approx 0.27$ per step, so five previewed steps are sufficient. Following the linear-inverted-pendulum argument of Kajita et al. [1], the ZMP reference $p$ is not placed at the foot centre but inset 12 mm toward the midline, which leaves the outer part of the sole free for disturbance rejection. During double support the ZMP slides from one inset point to the next. The first step of a walk begins with an anticipatory transfer of the ZMP onto the future swing foot, so that the first lift-off does not throw the CoM toward the swing side. The CoM reference is recovered from the DCM reference by the stable first-order filter
$$
\dot c_{ref} = \omega_0 \left(\xi_{ref} - c_{ref}\right),
$$
integrated on the plan's own state, so that measurement noise does not enter the reference. The tracking error handed to the controller is saturated at 6 cm by pulling the reference toward the robot, never past the plan.

**Capture-point foothold correction.** Measured state enters the plan only through a bounded correction of the next foothold, following capture-point stepping [45]. During swing, the measured DCM is propagated to touchdown under the current support ZMP $p_s$ over the remaining step time $T_{rem}$,
$$
\hat\xi_{td} = p_s + \left(\xi - p_s\right) e^{\omega_0 T_{rem}},
$$
and the foothold that would leave the planned DCM offset beyond the next foot is computed. The error is measured against that *offset*, not against the planned end-of-step DCM itself, because the latter moves with the correction (the chain is rebuilt from the corrected foothold) and a law written on it settles at only a fraction $k/(1+k)$ of the error. The applied correction is a fraction $k$ (the capture gain, 0.7 by default; 1.0 is dead-beat) of the full placement, is clamped to 0.20 m from the nominal foothold, is projected back into a stride box and a minimum lateral foot separation of 0.16 m, and, after mid-swing, is limited to what the swing foot can still reach at 0.45 m/s in the remaining swing time. The foothold is frozen once a configurable fraction of the swing has elapsed. During the first two steps only the forward component is applied.

**Swing trajectories.** The swing foot follows an analytic arc: the horizontal motion is a smoothstep $3s^2 - 2s^3$ in the swing phase $s \in [0,1]$, so that the foot leaves and lands with zero horizontal speed, and the vertical motion is a half sine of the commanded clearance. Analytic velocity and acceleration are passed to the WBC as feed-forward. The foot's yaw is interpolated from lift-off to the planned foothold yaw.

**Touchdown and timing.** The clock leaves single support when the swing-foot centre is within 8 mm of the ground and, if the foot actually left the ground, within 30 mm of its planned foothold and with at least one sole point in contact. After 75 % of the swing such a contact may plant the foot early; if the foot is still high when the step time elapses, single support is extended by up to 0.2 s.

**Speed-dependent cadence.** If the operator or the language model sets only a speed, the cycle period, duty factor and stance width are filled in from a schedule measured on this plant: period from 0.80 s to 0.64 s, duty factor from 0.84 to 0.74 and stance width from 0.22 m to 0.24 m as the speed goes from 0 to 0.5 m/s, clipped to the safe bands of Table 2. A high duty factor at low speed matters: on this plant a duty factor of 0.65 at 0.2 m/s falls within about 3 s. Any parameter set explicitly overrides the schedule. Changes to period, duty factor, width and swing height take effect only at step boundaries and are slewed (0.04 s, 0.02, 15 mm and 10 mm per step) so that an edit never jumps the swing phase of a foot that is in the air.

**Heading, speed ramp and turn settling.** The commanded heading is a goal that the footstep chain approaches at the turn rate. Forward speed is ramped at a configurable acceleration and is cut toward a 0.10 m/s crawl as the heading error grows from 0.35 rad to 0.85 rad. Following the gait-transition logic of the open-source whole-body humanoid MPC project [49], the gait stays on the crawl after a large turn until the heading error has been below 0.10 rad for two steps. The torso yaw reference is interpolated across each step, and both hip-yaw joints are held so that each foot stays square to it.

**Go-to-goal.** A world-frame goal point can be handed to the planner. The planner then re-aims the heading at the goal every tick (frozen within 0.30 m of the goal, where the bearing swings with every lateral sway), and commands the approach speed
$$
v = \min\Big(\max\big(k_g (d - d_{tol}),\ v_{min}\big),\ v_{cruise}\Big),
$$
with $k_g = 0.5\ \text{s}^{-1}$, $v_{min} = 0.10$ m/s, $d$ the distance from the pelvis to the goal, $d_{tol}$ the arrival tolerance and $v_{cruise}$ the commanded speed. A stop is requested at 80 % of the tolerance; the robot finishes the step in progress and stands. If the settled stand drifts more than 5 cm past the tolerance, walking resumes. Closing the position loop in the planner, rather than through repeated language-model calls, is what allows the orchestrator to issue a goal and sleep.

**Stopping.** A stand request finishes the step in the air, ramps the speed to zero, and enters stand once both feet are down, the speed along the heading is below 0.12 m/s and the pelvis is within 6 cm of the foot midpoint. The gates are loosened after four extra steps, and after eight step boundaries the robot stands anyway (waiting up to twelve for both soles to be down). This bound matters under model error, which can otherwise hold the body outside the gates indefinitely.

**Alternative stepping law.** A second stack keeps all of the above and replaces only the foothold correction with the angular-momentum linear-inverted-pendulum (ALIP) stepping law of Xiong and Ames [50], with angular momentum about the contact as the second state, as motivated by Gong and Grizzle [51]. The orchestrator interface is identical for both stacks.

### 4.4 Centroidal convex MPC

The MPC follows the convex single-rigid-body formulation of Di Carlo et al. [4], which has been carried to bipeds with finite feet by Li and Nguyen [52].

**State and dynamics.** The state is
$$
x = \left[\Theta^\top,\ c^\top,\ \omega^\top,\ \dot c^\top,\ -g\right]^\top \in \mathbb{R}^{13},
$$
where the constant last entry carries gravity so that the dynamics remain linear. Under the small-roll-and-pitch assumption, with $R_z(\psi)$ the yaw rotation and $\hat I$ the world-frame centroidal inertia of the belief model,
$$
\dot\Theta \approx R_z(\psi)^\top \omega,\qquad
\ddot c = \frac{1}{\hat m}\sum_{i=1}^{8} f_i + g,\qquad
\dot\omega \approx \hat I^{-1} \sum_{i=1}^{8} (r_i - c) \times f_i .
$$
These are discretised by forward Euler with $\Delta t = 50$ ms into $x_{k+1} = A\,x_k + B_k u_k$ over a horizon of six steps (0.30 s), where $u_k$ stacks the 24 force components. $A$ depends only on the current yaw. $B_k$ depends on the contact positions and the CoM at step $k$ and is rebuilt per step.

**Contact positions over the horizon.** The gait planner supplies, for every horizon step, which feet are planted and where each foot centre will be (its planned foothold if scheduled down, its point on the swing arc otherwise) together with the foot's planned yaw. The four sole points are placed around each planned centre using the sole offsets measured on the robot at that instant, rotated by the change in foot yaw. The CoM entering $B_k$ is not the reference: it is a forward rollout of the translational dynamics under the force plan from the previous solve. This linearises the bilinear moment term about the last primal solution, in the spirit of real-time iteration [53], while keeping a single convex QP per solve.

**Constraints.** For every sole point $i$ and horizon step $k$:

- a linearised friction pyramid, $|f_{x}| \le \mu f_{z}$ and $|f_{y}| \le \mu f_{z}$;
- normal-force bounds $s_{i,k} f_{min} \le f_{z} \le s_{i,k} f_{max}$, with $s_{i,k} \in \{0,1\}$ the planned contact state, $f_{min} = 5$ N and $f_{max} = 400$ N. The positive minimum keeps every planted point loaded, which is what makes a two-foot stand stiff; an airborne point is forced to zero.

For every foot $j$ and horizon step $k$, the centre of pressure is constrained to the physical sole, following Sleiman et al. [5]. Writing $o_i = (o_i^{\parallel}, o_i^{\perp})$ for the offset of sole point $i$ from the foot centre in the foot's own yaw frame, $a = 85$ mm for the sole half-length and $b = 30 - 2 = 28$ mm for the half-width less a numerical margin,
$$
\sum_{i \in j} \big(\pm o_i^{\parallel} - a\big) f_{z,i} \le 0, \qquad
\sum_{i \in j} \big(\pm o_i^{\perp} - b\big) f_{z,i} \le 0 ,
$$
which is $|\text{CoP}^{\parallel}_j| \le a$ and $|\text{CoP}^{\perp}_j| \le b$ written linearly in the normal forces. The safety margin for disturbance rejection is placed on the ZMP *reference* (Section 4.3), not on this box, so the full sole remains available to the MPC.

**Cost.** The MPC minimises
$$
J = \sum_{k=1}^{N} \left\| x_k - x^{ref}_k \right\|^2_{Q_k} + \epsilon \sum_{k=0}^{N-1} \|u_k\|^2 ,
$$
with diagonal $Q$ (roll and pitch 500, yaw 300; CoM horizontal 120, height 1000; angular velocity 10; linear velocity 60) and $\epsilon = 10^{-6}$. The force term only selects an even force distribution from the redundant eight-point null space and must stay several orders of magnitude below the state weights. The height weight at step $k$ is scaled by the fraction of sole points planted at that step, so that single support does not spend force on a height that one foot cannot hold. The reference translates: the CoM reference at step $k$ is $c_{ref} + \dot c_{ref}\, k\Delta t$ and the yaw reference is $\psi + \dot\psi_{ref}\, k\Delta t$. A fixed position target combined with a non-zero velocity target is contradictory, and with it the position term brakes every step.

The problem is condensed into a single QP in the 144 force variables, with 240 friction and normal-force rows and 48 centre-of-pressure rows. Only the first force block is applied. The weighted residual of each of the twelve state channels, summed over the horizon, is exported to the telemetry as the *state cost* (Section 6.2).

### 4.5 Whole-body QP

The WBC follows the weighted-task formulation used in MPC + whole-body-control stacks [43] and in torque-controlled humanoids [6], [54]. Unlike Herzog et al. it uses one weighted QP rather than a strict hierarchy [55], [6].

**Decision variables and constraints.** The decision vector is $z = [\ddot q^\top, f^\top]^\top \in \mathbb{R}^{59}$. Only physics is imposed as a hard constraint:
$$
\hat M_b(q)\,\ddot q + \hat h_b = J_{c,b}^\top f \quad\text{(unactuated floating base)},
$$
$$
|f_x|, |f_y| \le \mu f_z,\qquad s_i f_{min} \le f_z \le s_i f_{max}\quad\text{(friction and normal bounds)},
$$
$$
-\tau_{max} \le \hat M_a \ddot q + \hat h_a - J_{c,a}^\top f \le \tau_{max}\quad\text{(torque limits on the implied joint torque)}.
$$

**Tasks.** Every task is a weighted quadratic residual:
$$
\min_{z}\ w_c \left\| J_c \ddot q + \dot J_c \dot q + k_{c}\, J_c \dot q \right\|^2
+ \sum_{t} w_t \left\| J_t \ddot q + \dot J_t \dot q - a_t^\star \right\|^2
+ w_f \left\| f - f^{MPC} \right\|^2
+ \lambda \|z\|^2 .
$$
The first term holds planted sole points still, with pure velocity damping $k_c$; it is a heavily weighted cost ($w_c = 2000$) rather than an equality constraint. This is a deliberate departure: as a heel lands with residual velocity, a hard "hold this point" row can make the program infeasible at the instant the robot most needs an answer, whereas with the contact task in the cost, $f = 0$ with a free-falling $\ddot q$ always satisfies the remaining constraints, and the solution degrades smoothly. The task set $t$ comprises:

| Task | Target | Weight | Notes |
|---|---|---|---|
| CoM / base position | $a^\star = K_p (c_{ref} - c) - K_d (\dot c - \dot c_{ref})$, saturated at 20 m/s² | 10 | applied to the floating-base acceleration; the horizontal stiffness is halved while walking; the vertical stiffness is scaled by the planted fraction |
| Torso orientation | PD on the orientation error to the yaw reference, saturated at 40 rad/s² | 40 | both base tasks are scaled by the planted fraction, floored at 0.4 |
| Joint posture | PD toward the nominal stance, saturated at 200 rad/s² | 0.02 planted legs (damping only), 5 airborne legs, 5 waist and arms | a planted leg is already pinned by its contacts |
| MPC force tracking | $f^{MPC}$ | $5 \times 10^{-3}$ | lets the WBC deviate from the plan when kinematics require |
| Swing-foot position | arc acceleration + PD on position and velocity, minus $\dot J \dot q$, saturated at 120 m/s² | 500 | the actuator of the footstep plan; must be in the same decade as the contact task or the QP will not lift the foot |
| Swing-foot orientation | yaw tracked throughout; roll and pitch levelled after 70 % of swing, saturated at 80 rad/s² | 40 | before 70 %, ankle pitch and roll are held at the stance pose |
| Hip-yaw hold | foot square to the torso yaw reference | 30 | while walking, both legs |
| Stance-knee guard | light bias to a height-dependent knee angle; stiff hold if flexion drops below 15° | 12 / 200 | the knee table comes from a foot-fixed inverse kinematics solve over CoM heights; it prevents the height task from driving the knee through its stop |
| Sole levelling (stand) | flatten a sole that landed toe-first | 40 | only when exactly one foot is partially planted |

The joint torques are recovered from the solution as $\tau = \hat M_a \ddot q + \hat h_a - J_{c,a}^\top f$ and clipped to the (belief-scaled) limits.

### 4.6 Belief-aware actuation

The controller plans joint torques. The actuator command is obtained by dividing each joint torque by the believed actuator strength relative to its calibration, $\rho_i = \hat g_i / g_i^0$, where $\hat g_i$ is the believed gear ratio (equivalently, torque constant) and $g_i^0$ its nominal value:
$$
u_i = \operatorname{clip}\!\left(\frac{\tau_i}{\rho_i},\ -u_{max,i},\ u_{max,i}\right),
\qquad
\tau_{max,i} = \rho_i\, u_{max,i}.
$$
The torque-limit rows of the WBC use $\tau_{max,i}$, so a motor believed to be weak is both commanded harder and planned with less authority. An actuator believed dead ($\hat g_i = 0$) receives a zero command. The plant's true gear is never read.

### 4.7 Summary of borrowed elements and modifications

| Element | Source | Modification in LOKA's plant |
|---|---|---|
| Convex single-rigid-body MPC over contact forces | Di Carlo et al. [4]; biped extension by Li and Nguyen [52] | Four points per sole; contact schedule and swing-posed contact positions from the gait preview, rotated with planned foot yaw; linearisation about the previous force plan's CoM rollout [53]; height weight scaled by planted fraction; translating position reference; per-channel cost exported |
| Centre of pressure inside the sole | Sleiman et al. [5] | Linear per-foot CoP box in the foot's yaw frame on the full sole; the safety inset lives in the ZMP reference instead |
| Short horizon justified by a gait reference | Galliker et al. [44] | Adopted as a design argument only (0.3 s horizon); the solver remains the convex QP |
| MPC + WBC split | Kim et al. [43] | Single weighted QP; contact as a weighted cost; torque limits on the implied torque; belief-scaled torque limits; support-scaled base tasks |
| Weighted whole-body control on a humanoid | Herzog et al. [6]; Wensing and Orin [54] | Weighted rather than hierarchical [55]; swing-foot Cartesian and orientation tasks with analytic feed-forward; knee guard; hip-yaw hold |
| DCM walking pattern | Englsberger et al. [2], [3] | Chain anchored at the support foot, five-step preview with terminal rest; double-support ZMP transfer; opening anticipatory transfer; first-order CoM filter on plan state; saturated tracking error |
| ZMP inset inside the sole | Kajita et al. [1] (linear-inverted-pendulum argument) | 12 mm inset; Kajita's preview controller is not used |
| Capture-point stepping | Pratt et al. [45] | Partial gain; error measured as the offset past the target foothold; clamps, stride box, foot separation, late-swing reach budget, `foothold_retarget_s` freeze |
| Gait transitions | Open-source whole-body humanoid MPC [49] | Turn-settle dwell and speed-dependent cadence (logic re-implemented; schedule measured on this plant) |
| ALIP stepping (alternative stack) | Xiong and Ames [50]; Gong and Grizzle [51] | Nominal chain step plus ALIP correction on the predicted pre-impact error |
| Not adopted | Step-timing adaptation [56]; footstep location as an MPC decision variable [57] | Step timing was implemented and disabled after it degraded straight walking and push recovery on this plant; footstep optimisation inside the MPC was considered and not built |

### 4.8 Interface exposed to the orchestrator

The low-level controller exposes three groups of quantities. All edits are applied between two control ticks and are clamped to the listed bands. None of them changes the structure of either QP.

**Table 1. Task targets.**

| Target | Meaning | Bound |
|---|---|---|
| CoM height | CoM height above the sole plane | [0.50 m, the nominal stance height of about 0.70 m]; while walking, at least 0.60 m and slewed at 0.05 m/s |
| Torso yaw offset | Torso yaw relative to the feet while standing; ignored while walking | ±0.5 rad |
| Forward lean | CoM offset forward of the support centre (in the travel frame while walking) | 55 % of the current support margin in that direction, and at most 6 cm |
| Lateral lean | CoM offset to the left | same |

**Table 2. Gait-policy parameters.** The default values are those of the 0.25 m/s walk.

| Parameter | Band | Default | Notes |
|---|---|---|---|
| Mode | stand, walk, tread, limp | stand | stand cancels any goal; walk with no speed defaults to 0.25 m/s |
| Speed | [0, 0.30] m/s | 0.25 | the cruise speed when a goal is active |
| Heading | [−π, π] rad | 0 | world-frame goal; setting it alone cancels an active goal |
| Cycle period | [0.55, 1.10] s | 0.72 | follows the speed schedule unless set |
| Duty factor | [0.78, 0.85] | 0.79 | follows the speed schedule unless set |
| Maximum step length | [0.08, 0.40] m | 0.30 | |
| Swing clearance | [0.02, 0.08] m | 0.045 | |
| Stance width | [0.18, 0.28] m | 0.23 | follows the speed schedule unless set |
| Capture gain | [0.30, 1.00] | 0.70 | fraction of full capture-point placement |
| Speed ramp | [0.15, 1.60] m/s² | 0.50 | |
| `foothold_retarget_s` | [0.20, 0.90] | 0.70 | fraction of swing during which the foothold may still move; freezes afterward |
| Turn rate | [0.10, 0.80] rad/s | 0.40 | subject to the 0.12 rad per-step cap |
| Goal x, goal y | [−20, 20] m | – | setting either activates go-to-goal |
| Goal active | {0, 1} | 0 | |
| Goal tolerance | [0.05, 0.50] m | 0.15 | arrival radius |

The bands were measured on this plant with closed-loop 6 s straight walks at 0.25 m/s, varying one parameter at a time: outside them the robot falls within a few seconds (for example, a duty factor of 0.74, a period of 0.45 s, a clearance of 0.10 m, a width of 0.32 m, or a capture gain of 0).

**Table 3. Editable belief state.** Edits are written into the controller's private model, by the name of the body, surface or actuator in the robot description.

| Object | Attribute | Consequence in the controller |
|---|---|---|
| Body | Mass | The body's rotational inertia is scaled by the same ratio and the composite inertias are recomputed. The total mass used by the MPC and the gait planner is updated. Once the belief has settled (not during a search probe), the nominal stance geometry (CoM offset over the feet and the knee-height table) is re-measured. |
| Body | Centre of mass (3-vector in the body frame) | Composite CoM and inertia are recomputed; affects the centroidal state, the WBC dynamics and, once settled, the nominal stance. |
| Surface (floor or sole) | Sliding friction | The friction coefficients of both QPs are capped at $\hat\mu / \sqrt{2}$, which keeps the square friction pyramid inside the believed friction cone. A belief at or above nominal restores the configured values. |
| Actuator | Gear ratio (torque constant) | Command scaling and torque limits as in Section 4.6. Zero disables the actuator. |
| Terrain volume, or a flight of stairs expanded into volumes | Centre, size, yaw, top height (stairs: start, heading, step count, riser, tread, width, landing) | Solid blocks on the floor, held outside the belief MJCF (the controller never runs collision on it). With none, the controller is the flat-floor controller exactly. With any, the planner switches to terrain mode (Section 4.9). |

### 4.9 Terrain mode

When the terrain belief (Table 3) holds at least one volume, the gait planner and the controller switch to terrain mode. On a flat belief none of it runs, and flat walking is bit-identical to the controller without it. `scripts/flat_regress.py` checks this against a trace recorded from the pre-terrain commit (`tests/data/flat_regress_reference.npz`).

There are four terrain stacks, selected by `TERRAIN_STACK` in `loka/control/terrain.py` (`--terrain-stack` on `run_loka` and the bench scripts; `controller.terrain_stack` in eval suite YAMLs):
- **`classical`** (the default) assembles the humanoid stair controllers of the literature: IHMC's Atlas [72], [73]; Englsberger's divergent-component-of-motion work [3], [71]; Caron's HRP-4 stair stabilizer [74]; and AIST's open BaselineWalkingController [76], [75].
- **`heuristic`** is the stack tuned earlier in this project. It keeps the centroidal MPC as the force planner and adds empirically chosen terrain rules.
- **`wbto`** hands every active terrain belief to a Crocoddyl whole-body FDDP session (Section 4.9.7).
- **`auto`** keeps the classical stack on flat ground and single raised pads (curbs), and engages WBTO for multi-riser flights (two or more distinct tops ≥ `WBTO_RAISED_TOP` = 1.5 cm) and gap-like beliefs (two or more coplanar raised pads, or a raised → floor → raised scan). Routing is from the belief geometry only — no task id.

`classical` and `heuristic` build on the shared components in Section 4.9.1. `auto` / `wbto` reuse the same terrain belief, stance-support pad injection and foothold geometry, but replace the force / whole-body layer while engaged (Section 4.9.7). On `run_loka`, `--stack` is a separate flag that selects the flat-ground locomotion stack, `legacy_dcm` or `alip_footstep`.

#### 4.9.1 Shared components

**Terrain belief and footholds.**
- **Belief representation.** The belief is a list of solid boxes standing on the floor. A flight of stairs is expanded into one box per step, so the box for step \(k\) reaches from the floor to its tread height (`stairs_volumes`). The ground height at a point is the highest top among the boxes containing it, or the floor height.
- **Footholds carry a height.** A planned foothold is moved along the travel direction until the whole sole sits on one surface (`snap_foothold`). The sole is 0.17 m long and 0.06 m wide, grown by an edge margin of 2 cm for an oracle volume or 5 cm beside an orchestrator-declared one, whose edges are an estimate. A step that changes height by more than 0.16 m is refused.
- **Stair steps.** A footfall whose height differs from the same leg's previous footfall by 2 cm or more is a stair step.
- **Frozen landings.** Once a foothold's swing has started, it is no longer re-planned; capture corrections can still move it.
- **Measured tread heights.** At touchdown, the tread height the plan carries is replaced by the measured one. A touchdown that times out with the foot still in the air keeps the planned height and is not reported as a footfall, since that leg's ground estimate still belongs to the tread it left.

**Swing arc.** A swing that changes height first rises to 7 cm above the higher tread, then moves horizontally, then descends (quintic segments; the lift-then-move order is reversed for a step down). The stair swing time is stack specific (Sections 4.9.2 and 4.9.3). The transfer keeps the cadence's own 0.23 s, close to IHMC's simulated 0.25 s [73].

**CoM height.** It comes from the vertical channel of the 3D DCM [3]:
- each step's virtual repellent point (VRP) sits at its foothold height plus the walking height;
- the same backward recursion as in the horizontal plane, with per-step durations, gives the vertical DCM;
- the CoM height follows it on plan state through \(\dot z = \omega(\xi_z - z)\), with \(\omega\) fixed at the walking height.

While a height change is within 0.5 m ahead, or anywhere in the plan horizon, the walking height lowers to 0.68 m. A reach clamp then caps the height reference at what every planted leg can reach: 0.78 m from sole to CoM with toe-off, 0.72 m flat-footed. When the walk stops, the height reference rises back to the stand height at the walking slew rate instead of in one tick.

**Contact sensing without foot sensors.** `FootLoadEstimator` (`loka/control/contact_estimate.py`) works from proprioception alone:
- **What it solves.** The rows of the equation of motion that belong to one leg's six joints involve only that foot's contact. It therefore solves
  \[ J_{\ell}^\top w_\ell = M_\ell(q)\,\ddot q + h_\ell(q,\dot q) + \operatorname{diag}(a)\,\ddot q - \tau_{\ell} - \tau_{\mathrm{passive},\ell} \]
  for each foot's six-axis wrench \(w_\ell\), by least squares on the belief model. Here \(a\) is the rotor armature, which MuJoCo's recursive Newton-Euler leaves out; \(\tau_\ell\) is the motor-current torque; and \(\ddot q\) comes from differentiated encoder velocities. This is the residual-based contact estimation of [58]-[60].
- **Joints on a stop.** Their rows are dropped from that leg's fit (minimum-norm solution), because the stop's reaction torque appears in neither the motor current nor the model.

Contact is then decided per foot:
- **Planted foot.** It is compared against the height its own sole last rested at, so a foot on a tread and a foot on the floor are both down.
- **Swing foot.** It counts as down only while its leg carries more than 35 N. The runtime's slip signal uses the same rule (`planted_mask`).
- **Early contact.** A swing foot that takes load more than 1.5 cm above its target after 30% of the swing has met ground early. Its landing is re-planned at the measured height.
- **Blocked swing.** A swing foot carrying more than 40 N between 5% and 70% of the swing is blocked. This is only reported to the runtime.

**Touchdown on an uncertain tread.** A believed tread height carries an error range, the case of a VLM's geometry estimate. The weight moves onto a foot only once the foot is down:
- **Tread higher than believed.** On a stair landing, a loaded swing foot up to 4 cm above the believed tread counts as down (`TOUCHDOWN_BAND`).
- **Tread lower than believed.** The step clock holds at the end of the swing while the foot is unloaded (up to 0.35 s). The swing target sinks at 0.25 m/s, then at 0.6 m/s with velocity feed-forward once the unloaded sole is below the believed tread (`REACH_DOWN_FAST`). The slow phase lets a foot resting on a correct tread load without being driven into it.
- **No early commit on stair landings.** A stair landing that touches before the step time is accepted as a contact, but the step does not end early. Moving the weight before the plan does left the CoM behind the upper foot on step-ups.
- **No force on an airborne foot.** The classical stabilizer gives no force to a foot the plan calls planted that neither touches nor carries load (`TERRAIN_FORCE_GATING`).

  With a wrong believed riser over a real 0.10 m one, refined at each touchdown as the runtime does (three seeds each):

  | Believed riser | Curb walk-across, before | after | Four-step flight, highest tread before | after |
  |---|---|---|---|---|
  | 0.07 m | 3/3 | 3/3 | 0.12 m | 0.12 m |
  | 0.10 m | 3/3 | 3/3 | 0.42 m | 0.43 m |
  | 0.12 m | 0/3 | 3/3 | 0.15 m | 0.33 m |
  | 0.14 m | 0/3 | 3/3 | 0.14 m | 0.40 m (1/3 complete) |

  Before, a foot that stopped in the air over a lower tread took the weight anyway and the robot fell sideways over it. With the oracle belief (ten seeds) the curb is 10/10, the 0.08 m flight 6/10 and the 0.10 m flight 2/10, against 4/10 for that flight before this change.

**Whole-body QP on terrain.** The WBC (Section 4.4) tracks the contact forces it is given 100 times harder than on flat ground (`TERRAIN_FORCE_WEIGHT_SCALE`), as whole-body impulse control does [43].
- **Why.** At the flat weight the WBC re-solved the force distribution from its own base and posture tasks. On every step-up it unloaded the trailing foot the force planner was pushing with (4 N of a planned 257 N) and braked the CoM with a backward force under the upper foot. This one change took the oracle curb from 0/5 to 5/5.
- **Trailing-foot toe-off.** In double support across treads, once the capture point is past the lower foot's toe line and inside the toe polygon, that foot's heel points leave the contact set and the foot pivots on its toes [71], [73].
- **Joint limits.** The QP has no joint-range rows on flat ground. Inside 0.1 rad of a leg joint's stop, its posture target becomes a velocity damper [77], since the G1's ankle roll (±15°) and dorsiflexion (0.87 rad) stops otherwise block commanded motion silently. Hard joint-range rows in a separate terrain-mode QP instance (`JOINT_LIMIT_ROWS`) are implemented but off; see the table of tried changes below.
- **Knee bias.** The stance-knee bias is geometric (law of cosines, placing each hip at the CoM reference) rather than read from the flat-ground height table.

#### 4.9.2 Classical stack (default)

**Footstep plan, one foot per tread** (`_terrain_place`, `TerrainBelief.next_tread_center`).
- **Finding the next tread.** From the other foot's position, shifted sideways onto the swing foot's own line, the planner scans along the travel direction in 5 mm samples. The first sample whose believed height differs by 2 cm or more from the start of the scan is a riser; the next change in height ends that tread.
- **Where the foot goes.** To the middle of that tread. On a deep surface such as a landing, it goes 0.15 m past the edge (half of a 0.30 m tread). A tread too short for the sole plus both margins is skipped.
- **Reach limits.** Up to 0.32 m ahead of the other foot while on the floor, so the approach first closes on the riser, and up to 0.40 m once on a tread. The result has to pass the sole-on-one-surface test. Otherwise the ordinary snap applies.
- **Gait.** This is a step-over gait: each swing crosses two treads and two risers, as on Atlas and HRP-4.
- **When it is skipped.** The rule is skipped while the walk is stopping (`_stop_requested`) or no longer striding forward (nominal stride under 2 cm), so a goal on a tread is not overshot one tread per step.

**Stair timing.** The swing time grows with the swing (IHMC's distance-scaled timing [73]):
\[ T_{\mathrm{swing}} = 0.35\ \mathrm{s} + 0.6\ \mathrm{s/m}\cdot d_{xy} + 1.0\ \mathrm{s/m}\cdot |\Delta z| , \]
never below the cadence's swing time. A 0.3 m, 0.1 m swing takes 0.63 s, and a two-tread, two-riser swing (0.6 m, 0.2 m) about 0.9 s. The transfer stays 0.23 s.

**CoM plan (3D DCM with heel-to-toe VRP)** [3], [71]:
- **Horizontal plan.** The horizontal DCM is planned backward from the end of the horizon over the footholds. On a step that lands on or lifts off a tread, the VRP moves linearly from 3 cm behind to 4 cm ahead of the sole centre across the step.
- **Closed form.** For a VRP moving at constant rate \(v\) over a step of length \(T\),
  \[ \xi(t) = p(t) + \frac{v}{\omega} + \Bigl(\xi_T - p_T - \frac{v}{\omega}\Bigr)e^{\omega (t - T)} , \]
  which reduces to the usual fixed-VRP recursion on flat steps.
- **Vertical channel.** As in Section 4.9.1.
- **Trunk.** Upright. The lean of the heuristic stack is forced off.

**DCM stabilizer and contact-wrench distribution** (`loka/control/stabilizer.py`). While walking on terrain, this replaces the centroidal MPC as the force planner; the MPC is not solved. Following [2], [3], [74], [75]:
1. **DCM feedback.** With \(\xi = c + \dot c/\omega\), the plan's \(\xi_{\mathrm{ref}}\), and \(\dot\xi_{\mathrm{ref}} = \omega(\xi_{\mathrm{ref}} - p)\), the desired centroidal moment pivot is
   \[ r_{\mathrm{cmp}} = \xi - \frac{\dot\xi_{\mathrm{ref}}}{\omega} + \frac{k_\xi}{\omega}(\xi - \xi_{\mathrm{ref}}), \qquad k_\xi = 3\ \mathrm{s^{-1}} , \]
   so the DCM error decays at \(k_\xi\). Gains of 2 and 4.5 failed every run on the 0.08-0.10 m flights.
2. **Net force.** \(f_{xy} = m\omega^2(c_{xy} - r_{\mathrm{cmp}})\), and \(f_z = m(g + 50(z_{\mathrm{ref}} - z) + 14(\dot z_{\mathrm{ref}} - \dot z))\), with \(f_z\) never below 0.2 mg.
3. **Net moment about the CoM.** \(M = I_c \cdot 30\,e_R - 8\,L_c\). This holds the trunk at the commanded yaw and upright, and damps the centroidal angular momentum \(L_c\).
4. **Wrench distribution.** A QP over the 24 force components of the eight sole corners minimises \(\|\sum f_i - f\|^2 + 4\|\sum (p_i - c)\times f_i - M\|^2 + 10^{-4}\|f\|^2\). It enforces a friction pyramid (μ from the WBC configuration), \(f_z \in [1, 500]\) N on planted corners, and zero force on lifted ones. Matching the moment about the CoM puts the centre of pressure at the CMP. When the CMP leaves the support polygon, the QP returns the closest wrench the soles can apply.

The WBC tracks these forces at the terrain force weight. When the walk stops, the MPC is solved on the very next tick instead of waiting for its decimation slot. A change to the WBC configuration, such as a lower friction belief, rebuilds the distribution QP. The mass \(m\) is read from the belief on every tick, so a mass correction made after the robot has already walked on terrain reaches the vertical force and the DCM feedback; the inertia, CoM and angular momentum come from the belief model too, so an asymmetric payload in the belief moves the centre of pressure with the believed CoM.

**Step adjustment** (Griffin et al. [72]). The DCM capture law (Section 4.3) corrects the next foothold during the first 70% of the swing:
- **Across the stairs**, the correction may reach 0.20 m to catch a DCM that a 0.9 s two-tread swing lets diverge off the 6 cm sole.
- **Along the stairs**, it is clamped to 0.06 m and then projected back onto the tread the foothold was planned on.
- **Known mismatch, kept on purpose.** The capture prediction holds the support VRP at the sole centre while the plan moves it heel to toe. Making the prediction consistent with the plan lowered the classical stairs from 21/30 to 6/30 successes over 0.06-0.10 m risers. The resulting forward correction is part of what the stack's other parameters were tuned with.

**Left out.** Caron's foot damping (admittance) control [74]. It exists for position-controlled robots with ankle force-torque sensors. Here the WBC realises the wrench through joint torques, and the G1 has no foot sensors.

#### 4.9.3 Heuristic stack

- **Footholds.** The cruise stride (5.6 cm per step at 0.15 m/s) is snapped onto treads by `snap_foothold`. This alternates long step-ups with short joining steps; step-over and step-to tread planners are implemented but off (`STAIR_TREAD_STEPS`, `STAIR_GAIT`).
- **Stair timing.** Every stair swing takes 0.5 s, and there is no extra transfer time.
- **Forces.** The centroidal MPC (Section 4.2) plans the contact forces, using absolute contact heights in its preview. The WBC tracks them at the terrain force weight.
- **Velocity reference.** On a step that changes tread, the MPC tracks the DCM plan's forward rate rather than the cruise speed. A step over a riser is at least a sole length plus two edge margins, several cruise strides, and the CoM covers it in one step period only at the plan's rate.
- **Step adjustment.** The capture correction of a stair step is capped at 0.06 m in any direction.
- **Torso lean.** A 0.12 rad waist-pitch lean, an empirical heuristic for this stack rather than a literature component (model-based stair controllers keep the trunk upright). `TERRAIN_LEAN_MODE` selects:
  - `ramp` (default): fades in at 0.2 rad/s while a climb is in the plan horizon, and out after it;
  - `step`: full lean only on a step that changes tread;
  - `off`.

  The lean helps the climb but leaves a sideways drift and yaw wind-up on the flat top of a curb:

  | Lean mode | Mean highest tread, five-seed 0.10 m flight | Curb walk-across, runs stopping at (2.0, 0) |
  |---|---|---|
  | `ramp` | 0.46 m | 3 of 8 |
  | `step` | 0.42 m | 0 of 8 |
  | `off` | 0.37 m | 6 of 8 |

  The table was measured with a 0.15 rad lean at 0.3 rad/s. A later sweep of lean size and fade rate (`ramp`, oracle belief, five seeds on the 0.10 m flight and the four oracle curb walk-across runs) chose the current values:

  | Lean, fade rate | Mean highest tread | Flights completed | Curb walk-across |
  |---|---|---|---|
  | 0.15 rad, 0.3 rad/s | 0.43 m | 0 of 5 | 4 of 4 |
  | 0.15 rad, 0.15 rad/s | 0.42 m | 1 of 5 | 4 of 4 |
  | 0.12 rad, 0.2 rad/s | 0.44 m | 2 of 5 | 4 of 4 |
  | 0.08 rad, 0.15 rad/s | 0.38 m | 0 of 5 | 4 of 4 |

#### 4.9.4 Orchestrator side

- **Declaring terrain.** Model mutations of type `stairs` or `volume` write the terrain belief (Table 3).
- **Estimating the geometry from the camera.** The prompt gives no typical stair dimensions; the VLM infers everything from the image. The foot of the first riser comes from the floor-ray formulas of the camera section. The riser height is measured, not guessed, by single-view metrology [78]: a riser is a vertical face, so its bottom edge (row \(v_b\)) and its nosing (row \(v_t\)) are the same distance ahead. With \(y_n = (v - c_y)/f_y\) and \(r(v) = (\sin p + y_n\cos p)/(\cos p - y_n\sin p)\), the tangent of a pixel ray's angle below horizontal,
  \[ \text{riser} = h\Bigl(1 - \frac{r(v_t)}{r(v_b)}\Bigr) , \]
  with the camera height \(h\) and pitch \(p\) of the frame. With the G1 head camera, one image row is about 0.6 cm of riser 0.7 to 1.6 m ahead (a 0.10 m riser spans 15 to 17 rows), and closer than about 0.6 m the bottom edge leaves the image. The VLM writes \(v_b\), \(v_t\) and the result into its Analysis, so a wrong riser can be traced to a misread pixel or to the arithmetic. On the 0.10 m curb it read rows 415 and 398 against 414.3 and 397.2 from the scene geometry, and declared 0.10 m. Edges on a raised surface (a tread's or platform's far edge) are placed with the floor formulas using \(h - t\) in place of \(h\); with \(h\), the curb's far edge came out 2.63 m ahead instead of 2.43 m.
- **Approach procedure** (system prompt). A raised surface whose step up looks taller than 0.16 m is routed around unless the directive says otherwise. To step onto one, the orchestrator declares its best estimate, walks to a staging point well before it with a near_xy listener, and re-measures from the closer frame. When the edges are unclear it rounds the riser down: a riser declared too low makes the swing foot meet the tread early, which the controller absorbs; one declared too high is the failure mode Section 4.9.1 guards against.
- **Height refinement.** Each footfall on a believed volume measures its tread by leg kinematics. The runtime moves that volume's top to the measurement, and moves every higher step of the same flight with it.
- **Terrain faults.** These open a failure episode, with a terrain event and a TERRAIN telemetry section, when:
  - a footfall lands where the belief has no explanation for it;
  - a swing is blocked mid-air (joint-torque load on a swinging foot);
  - a swing foot meets load above its target where the belief has only floor.

#### 4.9.5 Oracle results

November 2026. The controller is given the plant's own terrain (`scripts/riser_sweep.py`, `scripts/stairs_gate.py`). The four-step flight has 0.30 m treads, and success means standing on the top landing for 1 s (for `stairs_up_down`, standing at (3.7, 0) past the descent). Classical stack, 10 seeds per cell, with the touchdown handling of Section 4.9.1:

| Scene | Riser 0.06 m | 0.07 m | 0.08 m | 0.10 m |
|---|---|---|---|---|
| Curb (one step, 1.5 m platform) | | | | 10/10 |
| Four-step flight | 10/10 | **9/10** | 6/10 | 2/10 |
| Irregular flight (0.07, 0.07, 0.10, 0.07 m) | | **9/10** | | |
| Up and down (three steps each way, 0.9 m landing) | 5/10 | **7/10** | | |

The stair scenes (`stairs_regular`, `stairs_irregular`, `stairs_up_down`) use 0.07 m risers, the bold cells; the curb keeps 0.10 m. Before the touchdown handling, the classical flight was 8/10, 10/10, 7/10 and 4/10 at 0.04, 0.06, 0.08 and 0.10 m, the curb 10/10 at 0.04 to 0.08 m and 9/10 at 0.10 m, the old irregular flight (0.10, 0.10, 0.14, 0.10 m) 0/5, and the up-and-down scene 0/5 at 0.06 and 0.08 m. The heuristic stack (5 seeds, not re-measured since) climbed the curb 5/5 at every riser and no flight.

Curb walk-across: a walk to (2.0, 0) on the curb platform, the walk that failed under LOKA. Over 8 runs (4 seeds with the oracle belief and 4 with the block a VLM declared), the classical stack stops at the goal in 8 of 8, within 8 cm. The heuristic stack with its lean ramp manages 3 of 8. With a wrong believed riser instead of the oracle, see the table in Section 4.9.1.

**Remaining failures of the classical stack:**
- **Taller flights.** At 0.10 m the four-step flight succeeds 2/10. The touchdown handling cost it two successes there (4/10 before) for the gains with wrong beliefs.
- **Up and down.** Before the touchdown handling it climbed and crossed the landing, then fell on the first step down: descent has no dedicated timing, and the descending leg's height estimate lags the tread. The 3/10 failures at 0.07 m have not been diagnosed.
- **Heuristic flights, for comparison.** They fail near the top. The snapped cruise stride alternates 0.3 m step-ups with near-zero joining steps, and the CoM reaches a tread with more momentum than the joining step can absorb.

**Known limitations:**
- **Ground-truth base pose.** The controller is given the simulator's floating-base pose. On hardware, base position comes from leg odometry and the IMU, which drift. Tread heights relative to the stance foot are proprioceptive; absolute positions are not.
- **Terrain declared mid-walk.** Footfalls already frozen read their height as the floor. That is right when the robot starts on the floor, but wrong if it starts on a raised surface.
- **Sensing timing.** \(\ddot q\) and the actuator torque used by the contact estimate belong to the start of the last physics substep, 1 ms before the pose they are paired with.
- **Earlier figure was wrong.** An "irregular 1/5" figure reported earlier came from a three-step 0.10 m flight: `--risers` replaced the riser list, and the scene file has no step count.

#### 4.9.6 Diagnosis and history

**Diagnosis tools.** `scripts/stairs_trace.py` labels each fall by the first constraint broken before it (torque saturation, joint limit, CoP at the sole edge, DCM error, MPC/WBC force gap, tilt, sideways foothold error, QP failure). `scripts/stair_feasibility.py` solves the step-up pose statically (leg IK plus a linear program over the sole-corner forces). At 0.10 m every phase has a feasible pose, with peak torque at most 0.47 of a limit. Reach binds, not torque: holding the CoM over the upper foot with the trailing foot down needs the CoM at most 0.62 m above the upper tread and the trailing foot toed off. At 0.15 m no such static pose exists, so the transfer has to be dynamic. `scripts/terrain_ablate.py` turns components off one at a time.

**Tried on the heuristic stack one at a time and turned off there**, each measured on the five-seed 0.10 m flight against a 0.42 m baseline. The classical stack uses the step-over plan and the heel-to-toe VRP together with its DCM stabilizer and lateral step adjustment, and with them it climbs; each alone made the heuristic stack worse.

| Change | Mean highest (m) |
|---|---|
| Tread-by-tread step-over | 0.21 |
| Tread-by-tread step-to | 0.13 |
| Hard joint-range rows in a terrain-only WBC | 0.36 |
| Heel-to-toe VRP [71] | 0.26 to 0.37 |
| Larger capture correction | 0.29 |
| Speed cap on the stair velocity | 0.10 to 0.24 |
| Lower walking height (0.62 to 0.64 m) | no gain |
| 0.6 s swing | no gain |

On the heuristic stack, four fixes in a row without a 2 cm gain triggered the stair plan's no-progress rule. The classical stack, which integrates the literature components instead of adding them one at a time, then met the stairs checkpoint.

**Tried on the classical stack and reverted** (10 seeds per riser over 0.06-0.10 m):

| Change | Result |
|---|---|
| Fix the stair swing time and arc type at lift-off, so capture and measured landings cannot change them mid-swing | 21/30 to 16/30 successes |
| Make the capture prediction use the moving VRP | 21/30 to 6/30 successes |
| Shorter distance-scaled swings | 0/20 successes |

In one earlier run, a vision-language orchestrator declared a curb from the camera image and the first footfall corrected its height, but the declared edges were 5 to 18 cm off. Later runs show the riser as the critical estimate: declared 2 to 5 cm too high (0.12 to 0.14 m over 0.10 m, 0.12 m over 0.07 m), the robot shifted its weight onto a foot that was still in the air and fell, which led to the touchdown handling of Section 4.9.1 and the riser measurement of Section 4.9.4. A declared tread of 0.25 m over a real 0.30 m one left the classical planner stepping in place short of the first riser, with no event to the orchestrator. Bench scripts: `scripts/stairs_gate.py`, `scripts/riser_sweep.py`, `scripts/terrain_ablate.py`; suite: `loka/config/eval_stairs.yaml`.

#### 4.9.7 Whole-body terrain stack (WBTO)

For gaps, the classical reduced-order stabilizer plans floor-height contacts into the trench or fights a sealed vision pad; oracle WBTO crosses cleanly. Single-pad curbs stay on the classical stack under `auto`, where touchdown refine corrects VLM height error tread-by-tread (early VLM-in-the-loop smokes showed forcing WBTO on a curb *hurting* success relative to classical despite oracle gates of 10/10). Multi-riser stairs and gap-like beliefs are the beliefs that `auto` routes to WBTO via `terrain_wants_wbto`. An optional whole-body trajectory-optimisation stack (`loka/control/wbto/`) takes over when `TERRAIN_STACK` is `auto` or `wbto` and Crocoddyl + Pinocchio are importable:

1. **Engagement.** Every torque tick asks `WbtoSession.maybe_step`. Under `auto` it engages only when `terrain_wants_wbto` is true (multi-height stairs: ≥2 distinct raised tops; or gap-like coplanar pads / raised→floor→raised), a gait goal is active, stance is ready (`auto_wbto_stance_ready`: floor approach OK; refuse seed-only support under raised soles), and the plant has not yet latched arrival. Under `wbto` every active belief engages. Flat walking and single-pad curbs stay on the classical plant. On engage failure, missing deps, fail cooldown, or torque-sat release the session hands control back and classical runs (with a one-time warning when deps are missing). Belief repairs while engaged: sealed-seam shrink, through-contact carve when a loaded sole falls to the floor under believed solid, proprioceptive touchdown events for refine, and release / replan cooldowns that do not tear down a tracking plan on a failed replan.
2. **Stance support.** Before planning, `ensure_stance_support` injects thin belief pads under the soles when vision volumes miss the feet, so a contact plan can start from a planted pose (also used by the classical path after the November 2026 gap hardening).
3. **Contact plan.** Footsteps are planned on the terrain belief toward the world goal (`loka/control/wbto/footsteps.py`).
4. **OCP and tracking.** A contact-constrained whole-body OCP on a Pinocchio twin of the G1 (arms locked) is solved by feasibility-driven DDP; a receding-horizon controller (`WholeBodyMpc`) tracks it with Riccati gains (`latency=1`, warm `max_iter=2`, cold `cold_iter=80`).
5. **Replan triggers.** Belief version changes (with a replan cooldown), or a goal move larger than 0.15 m, force a new plan.

**Oracle gate (November 2026).** With the plant's own terrain belief, `scripts/wbto_gate.py` reports 10/10 successes on `curb`, `stairs_regular` and `platform_gap` (seeds 0–9, results under `results/wbto_gate/`). Belief-error sweeps on stairs still fail when the declared riser is several centimetres off, so WBTO does not remove the need for accurate VLM geometry or touchdown refinement; it raises the ceiling when the belief is right. Mass / CoM / gear belief edits that LOKA writes into the MuJoCo belief model are not yet synced into the Pinocchio twin; terrain volumes are the belief channel that drives WBTO planning.

**Eval wiring.** Suite YAMLs set `controller.terrain_stack` (default `classical`). The paper vision configs (`eval_master.yaml`, `eval_master_vision.yaml`, `eval_master_vision_gpt62_sol.yaml`) use `auto`: flat / curb stay classical; stairs and `platform_gap` engage WBTO once the belief looks like a multi-riser flight or a gap *and* the session successfully engages. Empirically, the December 1 luna stairs refresh in `pace_20261202_master` still ran classical+refine on that worker image (0/10; Section 13.3)—routing intent is stairs→WBTO, but a failed engage falls back to classical.

---

## 5. Anomaly Detector

### 5.1 Rationale

A fault that the controller's model does not know about (an unexpected payload, a weakened motor, a slippery floor) first appears as a mismatch between the forces the robot actually exerts and the forces its model says the observed motion requires. It becomes a tracking error, a tilt or a fall only later, after the feedback loops have been saturated. Kinematic tracking error is also a poor detector for a robot whose commanded motion changes: an intentional crouch, lean or walk produces tracking transients that a correct model would fully explain. LOKA therefore detects anomalies in the space of generalised forces, using the residual between measured forces and the inverse dynamics of the belief model. This is closely related to model-based residuals for collision and contact detection on manipulators [58], [59] and humanoids [60], but is used here for a different purpose: to detect *where the controller's own model is wrong* and to drive the identification of the responsible parameter (Section 9).

The detector tracks three signals: the effort bias, the motor deficit and the stance slip.

### 5.2 Effort bias

At every control tick, after the plant has stepped, the *measured generalised force* is
$$
\tilde\tau = S^\top \tau_{m} + \hat\tau_{p} + \sum_{\ell \in \{L, R\}} J_{F,\ell}^\top \hat w_\ell + \tau_{ext},
$$
where $\tau_m$ is the torque the actuators actually applied (motor current), $\hat\tau_p$ the belief's passive joint force (damping), $\hat w_\ell \in \mathbb{R}^6$ the force and moment the ground exerts on foot $\ell$, $J_{F,\ell}$ the spatial Jacobian of that foot's centre, and $\tau_{ext}$ any externally applied generalised force known to the runtime. The belief model's inverse dynamics at the measured position, velocity and acceleration is computed with the recursive Newton–Euler algorithm [61],
$$
\hat\tau = \hat M(q)\,\ddot q + \hat h(q, \dot q).
$$
No foot force sensing is assumed; a factory G1 has none. The foot wrenches are read from the legs instead. The rows of the equation of motion that belong to leg $\ell$'s six joints involve only that foot's contact, and six joints resolve a six-axis wrench, so
$$
J_{F,\ell,a}^\top\, \hat w_\ell = \big(\hat\tau - S^\top\tau_m - \hat\tau_p\big)_{\ell},
$$
where $J_{F,\ell,a} \in \mathbb{R}^{6\times 6}$ is the block of $J_{F,\ell}$ on that leg's joints, solved by least squares. Because each leg measures its own foot, the load split between two planted feet, including any force the feet exert against each other, is measured rather than assumed. Inferring the contact forces from the six floating-base equations alone cannot do this: in double support it leaves that internal force undetermined, and in simulation it raised the healthy residual to about 24 Nm while walking.

Their difference $\Delta = \tilde\tau - \hat\tau \in \mathbb{R}^{35}$ is zero when the belief explains the motion. It has a floating-base part $\Delta_b \in \mathbb{R}^6$ and an actuated part $\Delta_a \in \mathbb{R}^{29}$. The leg rows of $\Delta_a$ are zero by construction, since they define $\hat w_\ell$; a model error appears on the floating base and on the waist and arm joints.

A torso payload or a centre-of-mass error acts mainly on the floating base, which has no actuator; a residual expressed only on joints would therefore miss most of it. LOKA resolves the base part through the contacts: it finds the minimum-norm set of contact forces that would account for the base residual,
$$
f_\Delta = \arg\min_{f} \left\| J_{c,b}^\top f - \Delta_b \right\|_2 = \big(J_{c,b}^\top\big)^{+} \Delta_b ,
$$
and maps those forces onto the actuated joints through the actuated block of the contact Jacobian. The *per-actuator effort deviation* is
$$
e = J_{c,a}^\top f_\Delta + \Delta_a \in \mathbb{R}^{29}.
$$
Each component has a direct physical reading. A persistent positive value means the plant is heavier along that joint than the belief (mass or CoM too low); a persistent negative value means the belief overshoots the plant; a symmetric positive pair at the knees indicates an additional mass on the trunk; a left–right difference of more than about 2 Nm between symmetric actuators indicates an asymmetric payload or a lateral CoM offset; a roll residual (waist roll, hip roll, ankle roll) points to the lateral CoM coordinate and a pitch residual (hip pitch, waist pitch, knee, ankle pitch) to the forward one.

The effort deviation is averaged over a window, $\bar e = \frac{1}{N}\sum_{n} e_n$, and summarised by its $\ell_1$ norm, the *effort bias*
$$
\beta = \|\bar e\|_1 = \sum_{i=1}^{29} |\bar e_i| \quad [\text{Nm}].
$$

### 5.3 Motor deficit

Effort bias catches errors in the rigid-body model but cannot distinguish a weak motor from a heavy limb. The motor deficit isolates actuator faults by comparing, per actuator, the torque the controller expected the motor to deliver with what it delivered:
$$
d_i = \rho_i\, u_i - \tau_{m,i},
$$
where $u_i$ is the command and $\rho_i$ the believed strength ratio (Section 4.6), so that $\rho_i u_i$ is the planned joint torque whenever the command is not saturated. A healthy motor gives $d_i = 0$. The windowed $\ell_1$ norm $\|\bar d\|_1$ is the *motor deficit*. Where the command is large enough to divide by ($|u_i| > 1$), the ratio $d_i / u_i$ estimates the error of the believed gear relative to the true one and is the signal used by the gear search (Section 9).

### 5.4 Stance slip

The stance slip is the planar *translation* speed of the fastest fully planted foot. For each foot whose four sole corners are all planted (within 5 mm of the estimated ground), the runtime takes the mean of those corner velocities in the ground plane and keeps the larger of the two feet:
$$
\sigma = \max_{\ell \in \{L,R\}:\ \text{all four corners planted}} \left\| \frac{1}{4}\sum_{i\in\mathcal{C}_\ell}\big(J_{c,i}\, \dot q\big)_{xy} \right\|.
$$
Using the mean (foot translation) rather than the fastest corner avoids false ice trips when the robot turns in place: a twisting planted foot moves its corners while the foot centre barely translates. On this plant a nominal turning start reads about 0.04 m/s of foot translation versus 0.37 m/s on the fastest corner; a $\mu=0.4$ floor reads about 0.4 m/s versus 1.4 m/s. The signal is averaged over the same window as the other detectors. A healthy walk stays below about 0.11 m/s; a low-friction floor does not. Persistent slip with a quiet motor deficit is attributed to friction rather than to a motor fault.

### 5.5 Windowing, triggering and immediate reflexes

**Windows.** While standing, all three signals are averaged over the last 100 control ticks (0.2 s). While walking, they are averaged over two full gait cycles (about 1.5 s at the default cadence), which removes the periodic forces of the gait from the mean. Nothing is published, and nothing can trigger, until the window is full, so a start-up transient is not mistaken for a fault. The window and all counters are reset when the robot switches between standing and walking.

**Trigger.** A tick is *out of bounds* if
$$
\beta > \beta_{th} \quad\lor\quad \|\bar d\|_1 > d_{th} \quad\lor\quad \bar\sigma > \sigma_{th},
$$
with $\beta_{th} = 6$ Nm (standing and walking), $d_{th} = 0.75$ Nm and $\sigma_{th} = 0.15$ m/s in the default configuration. The healthy effort bias, which includes joint friction the belief does not model, stays at or below 2.7 Nm standing and 2.4 Nm walking, and a corrected belief settles near 3 Nm. A 120 N, 50 ms lateral shove peaks at 5.1 Nm in the window average, so it does not open a fault; a 10 kg torso payload holds about 16 Nm while walking and 24 Nm while standing. For reference, a knee motor at 75 % strength produces a motor deficit of about 4 Nm while standing. A failure episode opens after 250 consecutive out-of-bounds ticks (0.5 s), and closes only after the signals have been back in bounds for more than 0.5 s and no belief search is running.

**Immediate reflexes.** Two actions are taken by the runtime itself, without waiting for the language model:

1. *Stand on fault.* If the robot is walking when a fault opens, the runtime commands the gait planner to stand before the orchestrator is invoked. The planner finishes the step in the air and stops (Section 4.3). The orchestrator is told that this happened.
2. *Walk lock-out.* While any of the three signals is out of bounds, the gait planner rejects any request to walk, whether it comes from the orchestrator directly or from a go-to-goal re-engagement. The orchestrator can only resume walking once its fix has brought the signals back in bounds.

### 5.6 Auxiliary friction estimate

Friction does not appear in the effort residual. It is identified from the foot forces of Section 5.2: a sole that slides sits on the boundary of its friction cone, so the ratio of tangential to normal force on that foot reads the friction coefficient. The runtime keeps a 2 s window of this ratio over feet that are planted, have a sole point sliding faster than 0.05 m/s, and carry more than 20 N, and freezes a copy of the window at the moment a fault trips. A friction search (Section 9) reads the 75th percentile of the frozen window, provided it contains at least 50 samples; the percentile rather than the mean is used because a partly stuck sole reads below the cone.

### 5.7 Computation in simulation and on hardware

All three signals use only quantities that a torque-controlled humanoid can measure; the plant's inertial parameters are never read, even in simulation.

| Quantity | In simulation | On a real robot |
|---|---|---|
| Joint position and velocity; floating-base pose and twist | Ground-truth plant state | Joint encoders, plus a floating-base estimator fusing leg kinematics and the inertial measurement unit [62], [63] |
| Generalised acceleration | The plant's acceleration at the step just taken | Numerical differentiation with low-pass filtering; alternatively, a generalised-momentum observer formulation removes the need for acceleration altogether [58], [59] |
| Applied actuator torque | The simulator's actuator generalised force (the stand-in for current-derived torque) | Motor current times torque constant times gear ratio, as reported by the motor drivers |
| Contact forces | Each foot's six-axis wrench from its leg's joint torques and the belief inverse dynamics (Section 5.2); the simulator's contact and constraint forces are never read | Same, from the motor-current joint torques; no foot sensing is needed. Accuracy follows the joint-torque estimate, particularly at the ankles, and degrades as a knee approaches full extension, where the leg Jacobian loses rank |
| Planted set | Belief kinematics at the measured state: sole point within 5 mm of the estimated floor | Same, optionally confirmed by the joint-torque foot load, or by probabilistic fusion of kinematics and dynamics [10], [64] |
| Slip velocity | Mean planar translation of each fully planted foot (four corner Jacobians × measured velocity; Section 5.4) | Same, with the estimated base velocity; related to slip signals used for slippery-ground locomotion on quadrupeds [11], [65] |
| Commanded torque | Output of the WBC after belief scaling | Same |
| Friction ratio | Tangential over normal component of the joint-torque foot force on a sliding foot | Same |

The detector requires no learned component and no training data. Its thresholds are the only tuned quantities; they sit just above the noise floor of the healthy plant.

---

## 6. Telemetry Compressor

### 6.1 Purpose

The controller produces about 500 states per second, each with hundreds of numbers. The compressor turns the most recent two seconds of this stream into a short, labelled text report that a language model can read reliably, in the spirit of REFLECT's hierarchical summaries of robot experience [38] but online, for proprioception, and with the anomaly signals of Section 5 at its centre. Three choices guide it:

1. **Explain each signal in place.** Every section carries a one-line definition of its numbers and their sign conventions, so that the model does not have to remember them from the system prompt.
2. **Rank by relevance.** Per-actuator quantities are sorted by magnitude, so the joints carrying the fault come first.
3. **Report direction explicitly.** Speeds that the model would otherwise have to sign itself (motion along the heading, motion toward the goal) are computed and labelled.

### 6.2 Sections

The report consists of the following sections, in this order (`synthesize_stand_telemetry` in `loka/agent/compress.py`). Sections without content are omitted. Prompt style may be `full` or `compact` (local runs default to compact).

**Full state (snapshot at the invocation).** Simulation time; pelvis position in the world frame; torso roll, pitch and yaw in degrees; orientation quaternion; linear and angular velocity; unsigned planar speed. Nested under the same heading are the progress lines: speed along the heading (positive in the commanded direction), and when a goal is active the goal position, distance to it, *closing speed* (velocity projected onto the goal direction) and a tag that reads *toward goal*, *walking backwards* or *moving away from goal*. Then the gait command (mode, speed, heading, whether the clock is stepping), the safe band of every gait parameter with its default (Table 2), and the heading quantities: the torso yaw reference, the heading goal, the raw heading error, a *gated* heading error that stays zero until the time a turn needs at the configured turn rate has elapsed, and the cross-track drift (a leaky integral of lateral velocity in the heading frame).

**Tracking cost (cost-detector ablation only).** When the anomaly observer is the cost tripwire (`observer.kind == "cost"`), a short `TRACKING COST` block reports the scalar that opens failure episodes. Full LOKA does not emit this section.

**Effort deviation.** The effort bias $\beta$, the current mode (standing or walking) and its threshold, and the current out-of-bounds streak against the streak length. Then all 29 per-actuator values of $\bar e$ by decreasing magnitude, with their signs. Then the motor deficit with its threshold and up to four actuators whose individual deficit exceeds 0.2 Nm. Then the stance slip with its threshold. Ablations that set `hide_residual` omit this entire section.

**Terrain.** Ground heights under each sole (measured from leg kinematics), foot loads from the joint-torque estimator, the next planned footholds, and proprioceptive footfall events (touchdown, early contact, blocked swing). Empty on a flat belief with no events. This is *not* object / link contact sensing: a factory G1 has none, so pressing on a prop shows up only as an external load in the effort residual. In VLM mode the system prompt tells the model to check the frame for an object against the robot before attributing a rise in $\beta$ to the model.

**State cost.** The MPC's weighted residual per state channel (roll, pitch, yaw, three CoM coordinates, three angular and three linear velocities), averaged over the detector's window. This tells the model which part of the centroidal state the controller is failing to track. When residuals are hidden (cost-detector ablation), this section remains so the model still has a tracking cue.

**Camera frame (VLM mode only).** The pose of the head camera at the instant the image was captured (Section 7.3).

Ablation variants also replace the compressor prose with a token-budgeted raw CSV of the telemetry window (`loka/agent/raw_telemetry.py`; Section 12).

### 6.3 Context sections

The compressor's report is the telemetry part of every user turn. The orchestrator turn wraps it with the following context, always in this order: the locked mission directives; the self-assigned plan; the active listeners; the live MPC parameters and live gait parameters; the current model belief, as a list of every edited parameter with its nominal and believed value and the time it was set. Failure-episode turns additionally begin with the episode header, the turn budget, any note that the runtime stopped a walk, and the *attempted fixes* of the episode, including the results of finished belief searches.

### 6.4 Example

The following is a truncated user turn from a logged evaluation run in which a 10 kg mass was added to the torso of the plant while the robot walked toward a goal at (3, 0) m. The runtime stood the robot, opened a failure episode, and invoked the orchestrator. Ellipses mark omitted lines, and some long lines are shortened. The run was logged before the self-assigned plan, motor deficit and stance slip were added to the report; those lines are shown in their current format with their values elided. The listener line is also shown in its current form.

```text
--- FAILURE EPISODE (round 1, t=4.59s) ---
Initial instability detected. Queue Belief_Searches for the model mismatch.
Orchestrator turn 1 of 6 this episode. The count resets when the bias returns to normal.
The runtime already set gait.mode=stand and gait.speed=0 before this call. [...]
Primary objective: Hold a robust standing balance on the Unitree G1, [...]

## ATTEMPTED FIXES
None. This is the first intervention for this failure episode.

## LOCKED MISSION DIRECTIVES
No operator mission directives. The standing charter applies: hold balance, and wait for a goal.

## SELF-ASSIGNED PLAN
None. When a directive needs more than one move [...], write one under Plan [...]

## ACTIVE LISTENERS
None armed. A periodic check still runs every 15 s.

## CURRENT MPC TUNABLES
  mpc.friction_mu: 0.5
  mpc.weight_orientation_rp: 500
  [...]
## CURRENT DCM TUNABLES
  gait.capture_gain: 0.7
  gait.duty_factor: 0.81
  gait.goal_x: 3
  gait.mode: 0 (stand)
  gait.speed: 0
  [...]

## CURRENT MODEL BELIEF
No active mutations. Internal model matches nominal MJCF.

## NEW TELEMETRY
FULL STATE (snapshot at this invoke)
  t=4.59s
  pelvis xyz [m] (x is pitch, y is roll, z is height): +0.587 -0.032 +0.789
  attitude [deg] roll=y pitch=x yaw=heading: -2.0 -1.4 +0.4
  linear vel xyz [m/s]: +0.236 -0.163 +0.023
  angular vel xyz [rad/s]: -0.598 -0.425 -0.290
  planar speed: 0.287 m/s  (unsigned; use along heading and closing speed for direction)
  gait cmd: mode=0.0 speed=0.0 heading=0.0 walking=False
  gait safe band (out of range is clipped): gait.speed [0, 0.3] default 0.25; [...]
  yaw_ref=0.000 heading_goal=0.0 heading_err_raw=0.0 heading_err_gated=0.0 cross_track=-0.0035

EFFORT DEVIATION [Nm]
  Measured force minus the belief model's inverse dynamics, resolved into actuators
  through the foot contacts. [...] A roll residual is a com y search. A pitch residual
  is a com x search. Height is a com z search.
  |bias|=7.38  mode=walking  threshold=6.0
  consecutive out of bounds: 250 / 250
  right_knee: +1.74
  left_knee: +1.74
  left_ankle_pitch: -1.38
  right_ankle_pitch: -1.27
  waist_pitch: -0.49
  right_hip_roll: -0.38
  [... 23 further actuators, all below 0.15 Nm ...]
  |motor|=[...]  threshold=0.75  commanded torque minus applied torque (current). [...]
  stance slip=[...] m/s  threshold=0.15  fastest fully planted foot translation, ground plane. [...]

STATE COST
  roll: 1.022   pitch: 0.3274   yaw: 0.2312
  x: 0.2421     y: 0.0243       z: 0.1558
  wx: 0.4271    wy: 0.2222      wz: 0.0958
  vx: 0.03925   vy: 0.7745      vz: 0.04539
```

The report points to the fault without naming it: the two knee residuals are positive, equal and the largest, and the remaining residuals are sagittal and nearly symmetric, which indicates added mass on the trunk rather than a lateral offset. (With the current report, a quiet motor deficit and low slip would additionally rule out a motor or friction fault.) The orchestrator replied by queueing a torso mass search followed by a forward CoM search and arming a wake-up for when the residual returned in bounds (Section 8.5). The search set the believed torso mass from 9.6 kg to 19.2 kg (the true value was 19.6 kg) and the effort bias fell from 7.4 Nm to 0.8 Nm.

---

## 7. High-Level Orchestrator

### 7.1 Model and invocation

The orchestrator is a general-purpose LLM, or a VLM when the camera is enabled, accessed through a hosted chat-completion API. It receives a system message and a user message (plus, within the memory window, the earlier exchanges of the same conversation) and must reply with YAML only. The reply is parsed with a safe YAML loader after stripping any Markdown code fences. The model identifier is a configuration parameter; no fine-tuning or in-context examples beyond the schema example in the system prompt are used.

### 7.2 When the orchestrator is invoked

The orchestrator is never polled at the control rate. It is invoked by exactly four kinds of events, checked every control tick in the following order:

1. **Operator directive.** A natural-language instruction from the operator (for example, "go to the chair"). It is stored as a *locked mission directive*: it is shown on every later turn, and nothing the orchestrator writes can edit, complete or remove it. If the sentence is a navigation request containing a coordinate pair, the parsed world point is shown beside it.
2. **Self-assigned listener.** A condition that the orchestrator itself armed on an earlier turn (Table 4), together with the message it wants to receive when the condition becomes true. Listeners are one-shot: a listener is removed when it fires. Several listeners that fire together are delivered in one turn.
3. **Anomaly.** A failure episode opened or continued by the anomaly detector (Section 5.5).
4. **Heartbeat.** A periodic check every 15 s, issued only when no failure episode is open and no other invocation has happened in that interval. It guards against a goal that was abandoned silently, for example because the robot was pushed away and no listener covered that case.

**Table 4. Listener conditions.**

| Condition | Parameters | Fires when |
|---|---|---|
| Near a point | world x, y; radius (default 0.4 m) | the pelvis is within the radius of the point |
| Heading error below | tolerance (default 0.15 rad) | the heading error is below the tolerance |
| Speed below | speed (default 0.05 m/s) | the planar speed is below the value |
| Pelvis below / above | height | the pelvis height crosses the value |
| After a delay | seconds | the delay has elapsed since the listener was armed |
| Residual in bounds | none | the effort bias is at or below the mode threshold and no belief search is running or queued |

**Gating.** An invocation is dispatched only if (i) no orchestrator call is in flight; (ii) at least 2 s of simulated time have passed since the last reply was applied (the cooldown, which lets the plant respond to an edit before it is judged); and (iii) no belief search is running or queued, since a search changes the belief deliberately and the orchestrator has delegated that interval. Operator directives are held until the orchestrator is idle and out of cooldown, and listeners are only evaluated then, so a listener whose condition is still true fires on the first such tick.

**Failure episodes and conversations.** Anomaly invocations belong to a *failure episode*, a multi-turn conversation that lasts from the opening of a fault until the detector reports the signals back in bounds for more than 0.5 s. An episode may use at most six orchestrator turns; after the last, the orchestrator is not called for that episode again, and the plant continues on the last applied configuration. Directive, listener and heartbeat invocations belong to a separate, long-lived *operator session*. Each conversation keeps its earlier exchanges in the context only while it has completed fewer than three turns; after that, each turn is composed from the current state alone, and the turn says so. What persists regardless of the memory window is the state the orchestrator wrote: the plan, the listeners, the belief, the gait and task targets, and the attempted fixes of the current episode while it is still within the memory window. This is why the self-assigned plan exists (Section 8.2).

### 7.3 What the orchestrator sees

**System message.** The same for every call within a run:

1. *Charter.* The orchestrator's role and its five duties (set task targets toward the directive; correct the belief by queueing searches; decide when to stand and walk; arm listeners; maintain its own plan), the semantics of goal-directed walking and turning in place, the meaning of each telemetry section and of each anomaly signal, how residual patterns map to search parameters (Section 5.2), the episode and memory rules, the reply schema with an annotated example, and a short list of problem-solving heuristics (for example, start a walk at 0.15 m/s; route around obstacles with waypoints that keep each heading change below 45°; search the mass of a body before its CoM coordinates).
2. *Robot model reference.* Generated from the robot description: the body tree with parent links and offsets; every joint with its type, its index in the position and velocity vectors and its range; every actuator with its joint, gear and command range; the list of mutable attributes (actuator gear, surface friction, body mass and CoM); and the kinematic part of the robot description file itself (MJCF). Together these make up most of the system message, which was about 62,000 characters long in the logged VLM runs.
3. *Camera description (VLM mode only).* The head camera's mount, intrinsics (default 512 × 512 pixels, 70° vertical field of view, pitched 30° down; photoreal navigation scenes override to 90° / 10° down, VLN-CE-like), the pixel-to-floor projection formulas from pinhole geometry, reference floor distances per image row, optionally the floor texture period for metric ranging (`vision.prompt_floor_metric`, on by default; wood-tile period on photoreal floors, checker on abstract), and navigation guidance for using the image. Prop identities are not named in the prompt; the model must read them from the image.

**User message.** The header for the invocation type, then the context and telemetry of Sections 6.2 and 6.3. In VLM mode it also carries one RGB image rendered from the head camera at the instant of dispatch, together with the camera's world pose. Only the current turn carries an image; earlier turns are kept as text.

**What the orchestrator does not see.** It is never told which fault was injected, when, or by how much. It does not see the plant's physical parameters, only its own belief. It does not see the footstep plan, the contact schedule or the QP internals beyond the per-channel MPC cost.

### 7.4 Reasoning before acting

Every reply must begin with a semantic-state section containing a one-line *hypothesis* (the single search or target change the reply makes) and a free-text *analysis* explaining what the telemetry shows and why the change follows. A reply without it is rejected as a whole. This makes the model state its diagnosis before it edits anything, following chain-of-thought [34] and reason-then-act prompting [35]; it also gives a human reviewer, and the model's own later turns (through the attempted-fixes section), a record of why each change was made.

### 7.5 Asynchronous, non-blocking execution

When an invocation is dispatched, the control thread composes the message list, copies it, and starts a background worker thread. It then returns immediately and continues to step the plant. The worker renders the camera image if needed (from a copy of the plant state taken at dispatch, in a separate rendering process, so that rendering never runs on the control thread), calls the API, parses the reply and places it on a result queue created for this dispatch only; a reply that arrives after it has been abandoned can therefore never be applied to a later turn.

At the start of every control tick the control thread checks the queue without blocking. When a reply is present, it is applied in full *between two ticks*: the tick that follows sees either none or all of the edits, never a partial state. Applying edits does not re-create either QP, because the problem structures are fixed (Section 4.1); parameter edits only change the numbers that the next solve reads, and the few constants that are baked into constraint matrices (friction coefficients, force bounds) are rewritten in place. Gait-timing edits are deferred to the next step boundary and slewed (Section 4.3). During the whole round trip, the robot keeps executing the last applied configuration. If the API call fails or the reply cannot be parsed, nothing is applied, and the cooldown starts as for a normal reply.

For evaluation, the reply can be applied in one of three ways: as soon as it arrives in wall-clock time (the deployment behaviour); after a fixed amount of *simulated* time, with the simulation blocking until the reply arrives if it is late, which makes runs reproducible regardless of API speed; or with zero simulated latency, which isolates the quality of the orchestrator's decisions from its latency. A reply that does not arrive within 120 s of wall-clock time is discarded.

---

## 8. Scratchpad: Belief State, Task State and Plan

### 8.1 Schema

The orchestrator's reply is a YAML document with the sections in Table 5. Every section except the semantic state is optional, and omitting a section leaves the corresponding state unchanged; this keeps replies short and makes every edit explicit. Section and field names that the model writes in the wrong case are normalised before parsing.

**Table 5. Scratchpad sections.**

| Section | Content | Effect |
|---|---|---|
| Semantic state (required) | Hypothesis; analysis | Logged; shown back in the episode's attempted fixes |
| Task targets | Any subset of Tables 1 and 2 | Clamped and applied to the controller |
| Belief searches | Ordered list of (kind, name, optional axis); kinds: mass, CoM, friction, gear | Queued for the belief-search executor (Section 9) |
| Listeners | List of (condition, parameters, message) from Table 4 | Replaces the armed set; an empty list clears it |
| Plan | Goal, rationale, steps, current step, notes | Creates or edits the self-assigned plan |
| Model mutations | List of (object type, name, attribute, value) | Written directly into the belief (Table 3) |

### 8.2 Capabilities

**Edit task targets and the gait policy.** The orchestrator can change the CoM height, lean and standing yaw, switch between stand, walk, tread and limp, set speed, heading and cadence, swing clearance, stance width, capture gain and turn rate, and hand the planner a world-frame goal (Section 4.3). A goal turns walking into a closed-loop behaviour of the plant: once set, the robot walks there, slows, stops inside the tolerance and walks back if pushed away, without further orchestrator calls. Turning on the spot is a walk with zero speed and a new heading. The gait parameters are also the orchestrator's means of adapting the walk to the environment and to an identified fault: the prompt suggests raising the swing clearance and slowing down to step over a low obstacle, and walking more slowly with longer double support after a friction search has lowered the believed friction. Raised ground is declared through the terrain belief (Table 3, Section 4.9); on a flat belief, footholds remain on the floor plane.

**Start belief searches.** The orchestrator names *which* parameter it believes is wrong (for example, the mass of the torso, the lateral CoM of the left shoulder, the floor friction or the gear of the right knee), in priority order. It does not supply the value; the executor of Section 9 identifies it. The system prompt instructs the model not to write a model mutation for a parameter it has queued, and to search a body's mass before its CoM coordinates.

**Edit the belief directly.** The model-mutation section writes an absolute value (a mass in kilograms, a CoM vector, a friction coefficient, a gear ratio) into the belief. It is intended for edits that cannot be identified by search, the main one being declaring an actuator dead (gear zero), which disables it (Section 4.6). Names are resolved against the robot description, tolerating case errors; unknown names are rejected.

**Arm listeners.** The orchestrator decides when it wants to be called next and with what message (Table 4). Because a call takes seconds and the robot keeps moving, the prompt asks the model to arm listeners *early* (for example, a proximity listener short of a waypoint rather than on it). The residual-in-bounds listener lets the model queue a search and ask to be woken once it has worked, at which point it resumes the interrupted walk.

**Maintain a self-assigned plan.** The plan is the orchestrator's own record of how it intends to satisfy the locked directives: a goal, a rationale, up to 12 steps, the index of the current step and free-text notes. It is shown on every turn with each step marked done, current or next, together with a revision number and the times it was written and last edited. A reply may edit any subset of fields (for example, only advance the current step), replace the steps (which resets the current step to the first unless one is given), or clear the plan. Because the conversation history is cut after three turns, the plan is the only place where the reasoning behind an earlier decision survives, for example why a waypoint was placed 0.9 m to the side of the direct line. It is the slow loop's equivalent of a reasoning scratchpad [36], made persistent and editable.

### 8.3 What the orchestrator cannot do

The interface rejects or ignores, independent of the prompt:

- **Controller costs, gains and constraints.** No parameter of either program can be written by the orchestrator: not the MPC's state weights, force weight, horizon, time step or force bounds, and not the WBC's task weights, stiffnesses and dampings, contact weight, force-tracking weight or acceleration limits. A section that tries to set them is ignored. The one controller quantity that follows the orchestrator's actions is the friction coefficient of both programs, and only indirectly, through the believed floor friction (Table 3). These parameters define the certified plant; early experiments in which a language model was allowed to rewrite them wholesale led to falls. Hey Robot! [30] and Language to Rewards [31] give the language model this authority; LOKA deliberately does not.
- **Footholds, contact schedules and trajectories.** These are computed by the gait planner and the MPC. The orchestrator can only change the policy parameters that shape them. This contrasts with interfaces in which a language model writes the contact pattern directly [29].
- **Code.** There is no execution path for generated code, in contrast with code-as-policy [25] and reward-code generation [31], [39].
- **Out-of-band values.** Every task target and gait parameter is clamped to its band (Tables 1 and 2); unknown keys and non-numeric values are dropped with a warning, without aborting the rest of the reply.
- **Mission directives.** The operator's directives are locked; directive or objective sections in a reply are ignored.
- **Walking while a fault is open.** Requests to walk are refused while any anomaly signal is out of bounds (Section 5.5).
- **Interrupting a search.** No orchestrator call is made while a belief search is running or queued (Section 7.2).

### 8.4 Persistent state

Across turns, the following state persists and is shown back to the orchestrator: the locked directives; the plan with its revision history; the armed listeners; the gait policy and task targets; the belief; and, within a failure episode, the attempted fixes together with the results of finished searches (for example, that the torso-mass search finished at 19.2 kg with the residual settled). Mutations accumulate as absolute values per parameter, so the latest value for a given body, surface or actuator replaces the earlier one.

### 8.5 Example reply

The reply to the turn shown in Section 6.4:

```yaml
Semantic_State:
  Hypothesis: "Search torso_link mass first, then its forward COM axis if the pitch residual remains."
  Analysis: "The bias is above the threshold and persistent; the runtime has already put
    the gait in stand, so I am not commanding a gait change. The bilateral knee residuals
    and near-symmetric sagittal pattern point to a shared model mismatch rather than a
    lateral imbalance. Search torso mass first while standing, then COM x for the
    pitch-related residual."
Belief_Searches:
  - kind: mass
    name: torso_link
  - kind: com
    name: torso_link
    axis: x
Listeners:
  - kind: bias_under_threshold
    message: "Check the standing balance after the belief search finishes."
```

---

## 9. Residual-Driven Belief Search

### 9.1 Rationale

Language models are good at qualitative diagnosis from structured evidence ("the knees carry an equal positive residual and the motors are healthy, so the trunk is heavier than believed") and poor at numerical identification under feedback. Identifying inertial parameters is a classical problem [8], [9], but full identification needs persistent excitation that a balancing humanoid cannot safely provide. LOKA splits the problem: the orchestrator chooses one scalar parameter, and a one-dimensional search drives the signed component of the effort residual that this parameter controls to zero, on the robot itself.

### 9.2 Signed error per parameter

Each search kind reads a signed scalar error from the windowed effort deviation $\bar e$ (Section 5.2) or the motor signals (Section 5.3). The sign is chosen so that a positive error means the parameter should increase.

| Kind | Signed error | Reasoning |
|---|---|---|
| Body mass | Mean of the two knee residuals | The knees carry the body's weight; a positive residual means the body is heavier than believed |
| CoM, lateral axis | Waist-roll residual | A lateral CoM offset loads the roll joints |
| CoM, forward axis | Negative mean of the hip-pitch and waist-pitch residuals | A forward or upward CoM shift makes the pitch residual positive, so the parameter is too large |
| CoM, vertical axis | Same as forward, with a much tighter tolerance | The vertical CoM coordinate influences the pitch residual far more weakly |
| Actuator gear | Negative gear-ratio error of the named actuator (Section 5.3) | Positive gear-ratio error means the believed motor is stronger than the real one |
| Friction | Not searched; estimated in one shot (Section 5.6) | Friction does not enter the effort residual |

### 9.3 Unbounded bracketing search

The value is found with an unbounded search in the sense of Bentley and Yao [67]: an expanding phase finds a bracket, then bisection closes it. Starting from the current belief $\theta_0$ (the nominal value, or the latest edit), each probe $\theta_n$ is written into the belief, the plant is given time to settle, and the signed error $\varepsilon_n$ is read.

*Expansion.* While no bracket exists, the parameter moves in the direction of the error's sign with a step that doubles each time. Mass and gear are scaled multiplicatively,
$$
\theta_{n+1} = \theta_n \cdot 2^{\operatorname{sign}(\varepsilon_n)} .
$$
For the CoM, which can be zero or negative, the offset from the nominal coordinate $\theta^0$ doubles, starting from 4 cm:
$$
\theta_{n+1} = \theta^0 + \operatorname{sign}(\varepsilon_n)\, \max\!\big(2\,|\theta_n - \theta^0|,\ 0.04\ \text{m}\big).
$$

*Bisection.* The largest probe with positive error and the smallest probe with negative error form the bracket $[\theta_{lo}, \theta_{hi}]$. Once both exist, the next probe is its midpoint.

*Termination.* The search stops, and writes the final value into the belief, when:

1. the error is within tolerance (0.4 Nm for mass and for the lateral and forward CoM; 0.05 Nm for the vertical CoM; 5 % gear-ratio error for gear);
2. the bracket is narrower than the value tolerance (1 % of the starting mass, at least 0.05 kg; 5 mm for the CoM; 5 % for gear);
3. the next probe would leave the parameter's range (mass 0.05 to 80 kg; CoM within 0.4 m of nominal; gear from zero to the larger of 5 and four times its starting value); or
4. fourteen probes have been made, in which case the probe with the smallest error is kept.

If, during expansion, a probe changed the parameter but the error changed by less than a small tolerance without a sign change, the parameter does not influence the residual; the search stops and *restores* the belief to its value before the search. This protects the belief from the language model naming the wrong parameter.

### 9.4 Probe protocol

**Measurement posture.** Searches are run while standing. If the robot is still finishing a fault stand, the first probe waits until it has stopped. If a search is started while the robot is walking, the gait is switched for the duration of the search to a high-stability *search gait* (stepping in place at zero speed with a wide stance of 0.28 m and a duty factor of 0.85), and restored afterwards.

**Settling.** Between probes, the executor waits for the detector's averaging window to be completely refilled under the new belief (0.2 s standing; two gait cycles walking), plus 0.2 s for the feedback loops and contacts to settle. Each probe therefore costs between 0.4 s and about 1.7 s, and a search of up to fourteen probes completes within seconds to tens of seconds.

**Gear searches.** While a gear search probes, the command scaling of Section 4.6 keeps using the gear value from before the search, so that a probe changes only the residual and not the torque the robot actually receives. The accepted value takes effect on the tick after the search ends.

**Sequencing and reporting.** Searches are executed one at a time, in the order the orchestrator listed them. The orchestrator is not called while the queue is non-empty. Each finished search appends a result line (parameter, final value, reason for termination) to the attempted fixes of the current episode. A search is abandoned and the queue cleared if the robot falls.

### 9.5 Effect of an accepted value

An accepted value enters the belief like any other edit (Table 3). The total mass used by the MPC and the gait planner is refreshed every tick from the belief; once the search queue is empty, the nominal stance geometry is re-measured from the new belief, so that, for example, a heavier torso produces a correspondingly adjusted standing posture. In the example of Section 6.4, the first doubling of the torso mass (9.6 kg to 19.2 kg) already brought the knee residual within tolerance; the subsequent forward-CoM search found its residual within tolerance at the starting value and left the CoM unchanged; and the effort bias fell from 7.4 Nm to 0.8 Nm, after which the orchestrator's residual-in-bounds listener fired.

---

## 10. Integrated Control Flow

Each 2 ms control tick executes the following steps. Only step 4 is on the critical path of balance; the others are bookkeeping that take a negligible fraction of the period, and no step waits on the language model.

1. **Events.** Apply scheduled plant events (fault injections and pushes in simulation).
2. **Drain the orchestrator.** If a reply is waiting, apply its scratchpad (Section 8) and enqueue its belief searches; start the cooldown.
3. **Rebuild the belief.** Reset the belief to nominal and re-apply all accepted edits; refresh the total mass and the friction caps.
4. **Control.** Gait planner, MPC (every tenth tick) and WBC compute joint torques on the belief; torques are converted to actuator commands with the believed actuator strength, dead actuators are zeroed, and the plant advances by two 1 ms physics steps.
5. **Detect.** Compute the effort deviation, motor deficit and stance slip; update the windows, the out-of-bounds streak and the walk lock-out; sample the friction ratio.
6. **Search.** Advance the belief-search executor (Section 9): wait, read the signed error, propose the next probe, or finish.
7. **Record.** Append the state to the 2 s telemetry buffer.
8. **Invoke.** If ungated: dispatch a pending operator directive; otherwise dispatch any fired listeners. If the fault streak is complete: stand if walking, open or continue the failure episode, and dispatch a failure turn within the episode's budget. Otherwise, if the signals have recovered and no search is running: close the episode, and dispatch a heartbeat if one is due.

---

## 11. Experimental Setup

The experiments ask whether LOKA makes a model-based humanoid controller robust to changes in the robot and its environment that its model does not know about, and how that robustness compares with a learned locomotion policy, without any training. Section 11.1 describes the G1 master evaluation; Section 11.2 describes remaining extensions (public benchmarks, VLA baselines) that are partly landed in code.

### 11.1 Current evaluation

**Platform and common protocol.** All experiments use the Unitree G1 with 29 actuated joints [46] simulated in MuJoCo [47], with the flat-ground controller of Section 4 (`legacy_dcm`) unless a task declares terrain. Flat scenes use the floor of Section 4.2 (sliding friction 1.0). The canonical assembled pack is `results/g1_master/pace_20261202_master` (summary: `results/g1_master/12_02_summary.csv`; provenance in that directory’s `MANIFEST.md`): **730 trials**, **10 trials** per condition (seeds 0–9), shared seeds across baselines, standing keyframe start, joint position/velocity noise of at most 0.005, offscreen, log rate 100 Hz. Flat Experiments 1–2 (including ablations and the text model ladder) come from `pace_20261112_032855` / `master_run_11_12.zip`. Vision Experiments 3–4 replace the November 12 classical / abstract cells with the `terrain_stack: auto` + photoreal refreshes described below. A *fall* is declared when the pelvis drops below 0.45 m. Every plant perturbation is hidden from the controller belief (Section 4.2). Orchestrator latency mode is **`fixed_sim` at 4.0 s** per call (temperature requested at 0.0; vendors that refuse 0 use their default and the turn records the decoding). A call that does not return within 120 s is abandoned.

For flat Experiments 1–2 the orchestrator uses a commercial language model with the text-only interface (camera off). Vision tasks (Experiments 3–4) attach the head camera on every turn.

**Experiment 1: walking to a goal under a perturbation.** The robot starts standing at the origin and is asked, at $t = 0$, to walk to the world point (3, 0) m at 0.15 m/s and to stop within 0.2 m of it. LOKA receives this request as a natural-language operator directive ("Walk to the world coordinate (3, 0) at 0.15 m/s and stop within 0.2 m."), which it must translate into targets itself. Baselines without a language interface receive the same goal, speed and tolerance written directly into their goal-following input. At $t = 5$ s, while the robot is walking, one of the six perturbations in Table 6 is applied. An episode succeeds when the pelvis is within 0.2 m of the goal; it fails on a fall, or on a timeout at 60 s of simulated time.

**Table 6. Perturbations in Experiment 1.** All are applied at $t = 5$ s.

| Condition | Change to the plant | Unknown to the controller as |
|---|---|---|
| Nominal | none | – |
| Torso payload | +10 kg on the torso | body mass |
| Shoulder payload | +7 kg on the left shoulder | body mass and an off-centre CoM |
| Weak knee | right-knee actuator strength reduced to 75 % | actuator gear |
| Low friction | floor friction coefficient reduced from 1.0 to 0.4 | surface friction |
| Lateral shove | 120 N for 50 ms at the pelvis, to the robot's left (6 N·s) | an external impulse; no model change |

The shove is a control condition: it changes no model parameter, so a correct response from LOKA is to recover and continue without identifying anything.

**Experiment 2: push resistance while standing with an asymmetric payload.** The robot stands. At $t = 2$ s a 10 kg mass is added to its left shoulder. After a further 10 s, which gives LOKA time to detect and correct the model error, a 50 ms lateral push is applied at the pelvis, and the robot is observed for 10 s more. The measured quantity is the largest push force the robot survives. It is found with the same unbounded search as in Section 9: starting from a bracket of 0 to 200 N, the upper bound is doubled (up to 2000 N) until a push topples the robot, and the bracket is then bisected to a resolution of 0.2 N. Every probe is a fresh episode from the same seed, and the search assumes that a force that topples the robot topples it at every larger force. If the payload alone topples the robot before the push, the score is zero.

**Baselines for Experiments 1–2 (and the ablation / model ladders).**

1. *Low-level controller.* The MPC and WBC of Section 4 with the same goal-following law, but without the anomaly detector, the orchestrator or the belief search. It isolates what LOKA adds.
2. *LOKA* (`loka`). Full system of Sections 5–9; default orchestrator `gpt-6-luna`.
3. *Unitree RL policy.* The open-source G1 velocity-tracking policy [42], trained with domain randomisation. Goal → body-frame velocity via a proportional heading-and-speed law; min commanded speed 0.25 m/s on this plant (time-to-goal is therefore not comparable with the 0.15 m/s model-based baselines).
4. *Ablations* (`loka_raw_telemetry`, `loka_cost_detector`, `loka_raw_and_cost`): Section 12.
5. *Model ladder* (`loka_gpt61_sol`, `loka_claude_haiku`, `loka_claude_sonnet` on flat text tasks; `loka_vision_gpt62_sol` on vision): same LOKA stack, different API models. Default vision orchestrator remains `gpt-6-luna` (`loka_vision`).

**Metrics.** For Experiment 1 we record, per condition and baseline:

- *Successes* and *falls*: counts out of the ten trials. The success rate is reported with a Wilson score interval [68].
- *Time to goal*: simulated time from the request to arrival, over successful trials only; a failure is not scored as the timeout.
- *Wall-clock time to goal*: real time from the start of the episode to arrival, over successful trials only. Under `fixed_sim` latency this is still informative for compute cost but simulated time is the protocol clock.
- *Path efficiency*: the straight-line distance from the starting pelvis position to the boundary of the goal region (the distance to the goal minus the 0.2 m arrival radius), divided by the length of the pelvis path actually walked, over successful trials only. The path is first smoothed with three passes of a centred 1 s moving average that keeps its end points, so the side-to-side sway of each step (one gait cycle is 0.64–0.80 s) is not counted as distance walked. Without this, a gait that sways more scores lower even on a straight walk. With the end points kept, the score cannot exceed 1.
- *Auxiliary quantities*: final distance to the goal, time of first fall, orchestrator turn / invocation counts, token counts when logged, wall-clock episode duration.

For Experiment 2 the metric is the largest survived push force. Continuous metrics are reported as the mean, the sample standard deviation and a 95 % Student-$t$ interval over trials.

**Experiment 3: vision terrain (curb, stairs, gap).** The head camera is on (default ego 512×512, 70° vertical FOV, pitched 30° down). The orchestrator must declare terrain volumes from the image and walk to a goal on the raised surface. Scenes: `curb` (0.10 m), `stairs_regular` (four 0.07 m risers), and `platform_gap` (0.10 m pads with a 0.10 m gap). Protocol: `controller.terrain_stack: auto` (Section 4.9.7)—curb stays classical + touchdown refine; stairs (multi-height belief) and gap *intend* WBTO when Crocoddyl + Pinocchio are importable and `WbtoSession` engages (failed engage falls back to classical). Baselines: `loka_vision` (`gpt-6-luna`) and `loka_vision_gpt62_sol` (`gpt-6.2-sol`). Metrics: successes, falls, time to goal, highest step height, camera frames, orchestrator counts.

**Experiment 4: language-goal navigation.** Same vision baselines and `terrain_stack: auto`. Scene: `navigation_photoreal` (CC0 Poly Haven materials / meshes, same layout and collisions as the abstract room; scene ego 90° FOV, 10° down, VLN-CE-like). Tasks: walk to the bookshelf (`nav_object_goal`); route instruction past box and chair (`nav_route`, with `route_followed`). Goal stand-off for scoring: (3.6, 0) ± 0.75 m. Metrics as in Experiment 1 plus prop collisions (and route followed on the route task).

**December 2 headline numbers** (`12_02_summary.csv`, 730 trials). Stand-push shoulder mass: LOKA **389 N** mean vs low-level **334 N** vs Unitree RL **235 N**. Goto-goal (`loka`): **10/10** on nominal, torso mass, shoulder mass, shove; **8/10** weak knee; **3/10** low friction (Unitree RL **10/10** on friction and weak knee—domain randomisation wins those cells). Ablations: Section 12. Vision under `auto` + photoreal: luna curb **6/10**, stairs **0/10**, gap **5/10**, nav object **4/10**, nav route **6/10** (route followed 5/6 successes); `gpt-6.2-sol` curb/stairs/gap **10/10**, nav object/route **9/10** (route followed 9/9). Full tables: Section 13.

### 11.2 Remaining evaluation

**HumanoidBench / public navigation.** Still deferred. HumanoidBench [66] is H1-centric; a G1 port or geometry transplant would be needed for fair comparison. The in-repo navigation rooms already exercise camera, waypoints and listeners.

**Vision-language-action baselines.** NaVILA [70] is integrated (`loka/vla/navila.py`) and exercised in `eval_navigation.yaml` / `eval_navigation_photoreal.yaml`, but was left out of the November 12 master (GPU jobs). It emits mid-level language actions translated into the same gait targets; it does **not** use NaVILA's original Isaac Lab locomotion policy (Go2/H1 only), so results measure high-level navigation on our MPC plant—the paper must say so. GR00T N1 [23] and LeVERB [69] remain optional discussion baselines. Official Habitat VLN-CE / Matterport3D evaluation stays deferred without an MP3D license; photoreal MuJoCo is the stand-in (`scripts/fetch_nav_room_assets.py`).

**Planned metrics (unchanged).** Success rate with Wilson intervals; simulated and wall-clock time; falls; orchestrator invocations by trigger; tokens / API cost; training cost (zero for LOKA); path efficiency to the goal boundary (Section 11.1).

---

## 12. Results: Ablations of the Detector and Compressor

This section reports the ablation suite from the G1 master evaluation (`results/g1_master/pace_20261112_032855`; extracted under `results/g1_ablations/g1_master_ablations_pace_20261112`). The task definitions match Section 11.1. Relative to the narrative protocol there, this run used **10 trials** per condition (seeds 0–9), orchestrator latency mode **`fixed_sim` at 4.0 s** per call, and temperature requested at 0.0. The quantitative tables below are therefore not interchangeable with any earlier five-trial / wall-latency ablation dump; the qualitative story is taken from the orchestrator reasoning logs (`loka_turns.jsonl`) of this run.

### 12.1 Ablated baselines

Three ablations remove one or both of the components that turn raw dynamics into a diagnosable report for the language model (Sections 5–6):

1. **`loka_raw_telemetry`.** The residual anomaly detector is kept. The compressor is replaced by a token-budgeted raw CSV of the last telemetry window (same token budget as the compressor would have used on that turn).
2. **`loka_cost_detector`.** Failure episodes open on windowed MPC tracking cost instead of effort bias / motor deficit / stance slip. Residual channels are hidden from the orchestrator (`hide_residual_telemetry`). The compressor (minus those channels) remains.
3. **`loka_raw_and_cost`.** Both changes at once: cost tripwire, residual channels hidden, raw CSV instead of compressor prose.

Full **`loka`** is the intact system. The point of the suite is not that every ablation must fail everywhere, but that **when diagnosis requires the right physical story**, removing the residual detector or the compressor changes what the model *says* and therefore what the belief search repairs.

### 12.2 Quantitative summary

**Table 7. Experiment 1 (`goto_goal`) success counts out of 10.**

| Perturbation | `loka` | raw telemetry | cost detector | raw + cost |
|---|---:|---:|---:|---:|
| Nominal | 10 | 10 | 10 | 10 |
| Torso mass (+10 kg) | 10 | 10 | 10 | 10 |
| Shoulder mass (+7 kg) | 10 | 9 | 0 | 0 |
| Weak right knee (×0.75) | 8 | 0 | 0 | 0 |
| Low friction (μ=0.4) | 3 | 1 | 0 | 3 |
| Lateral shove | 10 | 10 | 10 | 10 |

**Table 8. Experiment 2 (`stand_push` with shoulder mass): max survived push force (N), mean over 10 trials.**

| Baseline | Mean | Min–max |
|---|---:|---|
| `loka` | 389.2 | 379–395 |
| cost detector | 380.7 | 350–396 |
| raw + cost | 354.1 | 335–378 |
| raw telemetry | 263.0 | 148–387 |

Full LOKA is stable on stand-push. Raw telemetry collapses on several seeds. Cost detector stays close to full LOKA. The combo sits **between** the two singles—not below both. Section 12.4 explains why that is expected once the logs are read as coupled interfaces rather than independent module deletions.

### 12.3 Qualitative explanation from the reasoning logs

The numbers make sense once you read what the orchestrator *hypothesises* on the first failure turn. Across conditions, full LOKA’s compressor turns three residual channels into a short causal story (“motor deficit on right_knee”, “bilateral knee effort → mass”, “stance slip → friction”). The ablations either never open that conversation, or open it with a table that no longer points at the right cause.

#### Weak right knee: compressor + residual channels name the actuator

This is the cleanest ablation. On successful full-LOKA trials the first failure turn is almost always the same diagnosis:

> *“The right_knee motor deficit is −2.06 Nm, exceeding the 0.75 Nm threshold, while the effort bias and stance slip are below their thresholds. Queue a gear search for right_knee.”*

First search: `gear/right_knee` on **8/10** trials; **8/10** successes. The model is not inventing a clever plan—it is reading a labelled motor-deficit line that only exists because the residual detector computed it and the compressor surfaced it.

Raw telemetry still trips on residuals, but the CSV does not isolate the actuator. Typical first hypotheses become torso mass or COM:

> *“The effort deviations are distributed across multiple actuators without a clear isolated actuator… Search torso_link mass first.”*

First search: mass/COM on essentially every intervening trial; **0** gear searches; **0/10** successes (mostly timeout while chasing the wrong parameter).

Cost detector and raw+cost hide motor deficit entirely. When they intervene at all, they read height/roll tracking cost and again search mass/COM—never gear—and finish **0/10**. Several cost-detector episodes never open before the fall: the gear fault does not always push windowed MPC cost over the calibrated walk threshold in time.

**Intuition:** a weakened knee is a *local actuator* story. Without motor-deficit in the report, the language model defaults to the global stories it knows (mass, COM) and repairs the wrong thing.

#### Shoulder mass while walking: cost detector never gets a turn

Full LOKA and raw telemetry both stop on effort bias and queue `mass/torso_link` then `com/torso_link/y`, citing the dominant waist-roll residual (e.g. bias ≈ 21 Nm, waist_roll ≈ +9.6 Nm). That is enough for **10/10** and **9/10** successes.

Cost detector and raw+cost: **0/10**, and in this run **every** cost-detector shoulder-mass trial has only the initial directive turn—no failure episode before the fall. The asymmetric payload destabilises the walk faster than the cost tripwire opens a diagnose-and-stand cycle. Full LOKA’s residual tripwire is simply more sensitive to this fault class.

**Intuition:** here the compressor is not the bottleneck; **getting interrupted in time** is. Ablating the residual detector removes the interrupt.

#### Torso mass: “success” without repair is not the same as LOKA

All four baselines succeed **10/10** on +10 kg torso mass, but the logs split into two behaviours:

- Full LOKA and raw telemetry **always** open a failure episode and search `torso_link` mass (bilateral positive knee residuals in the compressor; broadly bilateral effort columns in the raw table). Time to goal is ~30–34 s because the robot stands, identifies, then resumes.
- Cost detector and raw+cost succeed with **≈1 orchestrator turn** (the directive only) on most trials—**no belief search**. Tracking cost never crosses the walk threshold, so they never stop to repair. They reach the goal faster (~19 s) by *limping* with the wrong model at 0.15 m/s.

**Intuition:** torso payload at this speed is **survivable without adaptation**. Cost-detector “wins” on time-to-goal because it **misses** the fault, not because a scalar cost is a better sensor. That must not be read as evidence that the residual detector or compressor are redundant; the weak-knee and shoulder-mass logs show where missing them is fatal.

#### Low friction: a noisy task where trigger × observation interact

Even full LOKA is only **3/10**. On its successes the compressor makes the causal link explicit:

> *“The motor deficit is zero, but stance slip is 0.186 m/s, above the 0.15 m/s threshold… search friction on floor.”*

Raw telemetry usually misreads the same transient as mass (**5/10** first searches are `mass/torso_link`; only one friction search) and finishes **1/10**. Cost detector alone never searches friction (**0/10**). Raw+cost matches full LOKA at **3/10**: on its three successes it also queued `friction/floor`, arguing from yaw / lateral-velocity / MPC-cost structure in the raw stream rather than from a stance-slip line.

**Intuition:** μ=0.4 is near the edge for everyone. Combo beating raw here is **not** “two removals help.” Cost changes *when* the stand happens; raw (with residuals stripped) still leaves enough state/cost columns for an occasional correct friction guess. With n=10 and a 30% full-system success rate, treat 3 vs 1 as noise-compatible, not as a main claim.

#### Stand-push: raw’s disasters are a residual×raw interaction

On stand-push after the shoulder payload, full LOKA’s first probe is stereotyped: effort bias ≫ threshold, waist_roll dominant, search torso mass then COM y—then a listener confirms bias is back under threshold before the next push probe. Mean force **389 N**, tight across seeds.

Raw telemetry’s mean **263 N** is driven by catastrophic seeds (≈148–197 N on trials 0, 1, 4, 7, 8). The hypotheses still mention mass/COM, but the raw table keeps large per-tick waist_roll effort spikes in view while the residual tripwire keeps re-opening episodes; recovery under successive push probes is fragile.

On **those same seeds**, raw+cost recovers to **≈335–354 N**. The cost tripwire plus hidden residual channels remove the residual-heavy CSV that raw-alone was reacting to. Cost-alone, which still has compressor structure, stays near full LOKA (**≈381 N**).

**Intuition:** raw telemetry is not “missing one helpful module.” It is **pairing the residual interrupt with a residual-dense table**. That pairing is what collapses stand-push. Putting the cost detector on top of raw breaks the pairing, so combo lands in the middle: better than raw-alone, worse than cost-alone (which kept the compressor).

### 12.4 Why “raw + cost” is not automatically the worst

A natural expectation is that removing two components should hurt at least as much as removing either one. That would hold if the ablations were independent deletions from an otherwise identical system. They are not:

| Baseline | What opens a failure episode | What the orchestrator reads |
|---|---|---|
| `loka` | residual bias / motor / slip | compressor report (residuals labelled) |
| raw telemetry | residual bias / motor / slip | raw CSV (**residuals visible**) |
| cost detector | MPC tracking cost | compressor (**residuals hidden**) |
| raw + cost | MPC tracking cost | raw CSV (**residuals hidden**) |

Combo is a **third operating point** (cost tripwire × stripped raw table), not the intersection of the two failure modes. Empirically:

- On stand-push, combo **mitigates** raw’s worst seeds by changing the tripwire and stripping residual columns, while still losing compressor structure relative to cost-alone → middle of the pack.
- On weak knee and walking shoulder mass, combo tracks the **worse** parent (cost): no motor-deficit story, or no timely interrupt → 0/10.
- On low friction, combo can match full LOKA’s low success count while raw alone does not; that is interaction on a noisy edge case, not evidence that compression is unnecessary.

### 12.5 Takeaway for the compressor and residual detector

Read together, the logs support a simple claim:

1. **Survivable model error** (torso mass at slow speed; shove with no model change) can look fine under aggressive ablations because the plant never needs a correct belief.
2. **Local or asymmetric faults** (weak knee; shoulder payload; stand-push recovery) need either a timely residual interrupt, a labelled residual report, or both. When those are removed, the orchestrator’s prose shifts from actuator- or residual-specific hypotheses to generic mass/COM stories—or never runs before the fall.
3. The telemetry compressor’s value is clearest where raw tables still contain the numbers but the model **fails to isolate the cause** (weak knee; most low-friction raw trials). The residual detector’s value is clearest where cost never opens an episode in time (shoulder mass under cost detector).

For paper drafting: lead with weak-knee and shoulder-mass (and stand-push raw collapse); treat torso-mass cost-detector speedups as missed detection; treat low-friction combo≥raw as a small-n interaction, not a headline.

---

## 13. Results: Flat Locomotion, Model Ladder, and Vision

This section reports the assembled December 2 master pack (`results/g1_master/pace_20261202_master`; `12_02_summary.csv`). Flat cells are the November 12 run; vision cells are the post–WBTO / photoreal refreshes listed in that pack’s `MANIFEST.md`. Every cell is **10 trials**. Ablations of the detector and compressor are Section 12 (same flat source).

### 13.1 Experiment 1 — walking under perturbation

**Table 9. `goto_goal` successes out of 10** (shared seeds 0–9). Mean simulated time to goal (s) over successes is in parentheses where useful for the model-based baselines.

| Perturbation | `loka` | low-level | Unitree RL | `gpt-6.1-sol` | Haiku 5.5 | Sonnet 5.5 |
|---|---:|---:|---:|---:|---:|---:|
| Nominal | 10 (22.7) | 10 (18.8) | 10 | 10 | 10 | 10 |
| Torso mass (+10 kg) | 10 (30.2) | 10 (15.7) | 10 | 10 | 10 | 10 |
| Shoulder mass (+7 kg) | 10 (33.3) | 0 | 1 | 10 | 10 | 9 |
| Weak right knee (×0.75) | 8 (39.1) | 5 (21.2) | 10 | 7 | 7 | 7 |
| Low friction (μ=0.4) | 3 (33.9) | 0 | 10 | 2 | 0 | 1 |
| Lateral shove | 10 (22.7) | 10 (18.8) | 10 | 10 | 10 | 10 |

Full LOKA (`gpt-6-luna`) matches or beats the frozen low-level controller wherever the model must change (shoulder mass, weak knee, friction). Unitree RL wins the two cells its domain randomisation covers (friction, weak knee) and collapses on the asymmetric shoulder payload (1/10). Among API models on the same LOKA stack, `gpt-6.1-sol` and Claude Sonnet track luna closely; Haiku loses the low-friction cell entirely and is slightly weaker on the weak knee.

### 13.2 Experiment 2 — stand-push with shoulder payload

**Table 10. Max survived lateral push force (N), mean over 10 trials** (shoulder mass at $t=2$ s, then unbounded push search).

| Baseline | Mean | Min–max |
|---|---:|---:|
| `loka` (`gpt-6-luna`) | 389.2 | 379–395 |
| `loka_gpt61_sol` | 389.3 | 379–395 |
| `loka_claude_sonnet` | 389.3 | 379–395 |
| `loka_cost_detector` | 380.7 | 350–396 |
| `loka_raw_and_cost` | 354.1 | 335–378 |
| low-level | 333.7 | 324–342 |
| `loka_claude_haiku` | 301.3 | 71–388 |
| `loka_raw_telemetry` | 263.0 | 148–387 |
| Unitree RL | 234.9 | 175–255 |

Full LOKA and the stronger text models sit in a tight band near 389 N. The frozen low-level controller is ~55 N lower. Raw telemetry and Haiku show seed-wise collapses; Unitree RL is lowest. Ablation commentary for the cost / raw rows is Section 12.3.

### 13.3 Experiments 3–4 — vision terrain and photoreal navigation

**Table 11. Vision successes out of 10** under `terrain_stack: auto` and photoreal navigation. Luna cells: curb + nav from `pace_20261123_203950`; stairs + gap from `pace_20261201_225758` (after conda-forge Pinocchio / Crocoddyl on the workers). Sol cells: full suite `pace_20261201_230805`, recorded as baseline `loka_vision_gpt62_sol`.

| Task | `loka_vision` (`gpt-6-luna`) | `loka_vision_gpt62_sol` (`gpt-6.2-sol`) |
|---|---:|---:|
| Curb (0.10 m) | 6/10 | 10/10 |
| Stairs (4 × 0.07 m) | 0/10 | 10/10 |
| Platform gap (0.10 m) | 5/10 | 10/10 |
| Nav object goal (photoreal) | 4/10 | 9/10 |
| Nav route (photoreal) | 6/10 | 9/10 |

Mean time to goal on successes: luna curb 14.8 s, gap 16.3 s, nav object 45.9 s, nav route 49.8 s; sol curb 14.9 s, stairs 16.5 s, gap 16.4 s, nav object 50.8 s, nav route 53.6 s. On `nav_route`, route-followed among successes is **5/6** (luna) and **9/9** (sol).

**Reading the vision table.** Oracle WBTO gates remain 10/10 on curb / stairs / gap with plant belief (`results/wbto_gate/`). The VLM-in-the-loop luna stairs cell is still a failure mode: that Dec 1 stairs refresh ran with multi-riser classical+refine behaviour and never produced a successful ascent (0/10, all falls). Luna gap reaches **5/10** once real Pinocchio/Crocoddyl are on the workers (Nov 23 was 0/10 with the wrong `pinocchio` wheel and no WBTO engage). `gpt-6.2-sol` clears terrain **10/10** and nearly clears photoreal nav (**9/10**), which is the ceiling claim for the current auto stack when the VLM geometry is good enough to engage WBTO cleanly. Do not average luna and sol into one “vision” number; they are different API models on the same harness.

### 13.4 Pack layout

| Artifact | Path |
|---|---|
| Assembled run directory | `results/g1_master/pace_20261202_master/` |
| Summary CSV | `results/g1_master/12_02_summary.csv` |
| Provenance / MANIFEST | `pace_20261202_master/MANIFEST.md`, `provenance.json` |
| Slim metadata zip (summaries + every `done.json`) | `results/g1_master/12_02_master_meta.zip` |
| Flat source zip | `results/g1_master/master_run_11_12.zip` |
| Ablation extract (unchanged) | `results/g1_ablations/g1_master_ablations_pace_20261112/` |

---

## 14. Notes for Drafting the Paper

These points are for the authors and should not appear in the paper.

1. **Paper draft vs this document.** `paper/sections/03_method.tex` now follows the residual detector, typed scratchpad and belief search of Sections 5–9 (the older effort-integral / plateau / `Error_Tracking` design is gone from both code and TeX). Remaining TeX oversimplifications to watch: it can still read as if `auto` hands *any* terrain volume to WBTO (implementation: curb stays classical; stairs/gap only via `terrain_wants_wbto`), and it may describe stance slip as max sole-point speed (implementation: mean translation of a fully planted foot; Section 5.4). Keep the paper's architecture figure rates aligned with the table in Section 2.3.
2. **Bibliography corrections.** SayTap is by Tang et al., not Ji et al. Sleiman et al. appeared in IEEE Robotics and Automation Letters, not Transactions on Robotics. Galliker et al.'s Humanoids 2022 title is "Planar bipedal locomotion with nonlinear model predictive control." Several entries in `paper/sections/references.tex` are placeholders ("Anonymous et al.") and need real author lists before submission.
3. **Hardware path.** All detector inputs exist on hardware (Section 5.7), but no estimator is in the loop yet: the simulation uses ground-truth state. The paper should say so plainly.
4. **Numbers to re-check before submission.** Thresholds and bands above are the early-December-2026 defaults in `loka/config/loka.yaml` (`stand/walk_threshold_nm: 6.0`, `motor_threshold_nm: 0.75`, `slip_threshold_mps: 0.15`). If they change, Sections 4.8, 5.5 and 9.3 need updating. Terrain claims should cite `terrain_stack` (`classical` vs `auto`/`wbto`), whether belief was oracle or VLM-declared, and whether WBTO actually engaged or fell back to classical.
5. **Comparability caveats in Experiment 1.** The reinforcement-learning baseline walks at no less than 0.25 m/s (suite option; earlier notes said 0.30) while the model-based baselines walk at 0.15 m/s, so its time to goal is not comparable; report time to goal only among model-based baselines, or hatch the RL time panels as the plots already do. Path efficiency is measured to the goal *boundary* (Section 11.1); keep that wording in the paper.
6. **Latency protocol.** The December 2 assembled pack (and its Nov 12 / vision sources) uses `fixed_sim` 4.0 s per orchestrator call. Prefer that over wall-clock-coupled latency for the paper tables.
7. **Language model name.** Name the exact API model IDs (`gpt-6-luna`, `gpt-6.1-sol`, `gpt-6.2-sol`, `claude-haiku-5-5`, `claude-sonnet-5-5`), temperature / decoding, and that vision turns attach a rendered ego frame (`detail: high`).
8. **Vision tables are VLM-in-the-loop under `auto`, not oracle WBTO.** Cite `12_02_summary.csv` / Section 13.3 and `pace_20261202_master/MANIFEST.md` for which cells are classical+refine vs WBTO-engaged. Oracle gates (`wbto_gate`) stay in the methodology as a ceiling, not as Experiment 3 numbers. Luna stairs 0/10 is a real failure mode to discuss (belief / stack path), not to silently replace with sol.
9. **Photoreal navigation** changes appearance and ego intrinsics (90°/10°), not task geometry. Disclose G1 head height vs VLN-CE's 1.25 m agent if comparing to VLN literature.
10. **WBTO Pinocchio twin** does not yet ingest LOKA mass/CoM/gear belief edits; only terrain volumes drive the whole-body plan. Do not claim payload adaptation while WBTO is engaged unless that sync lands.
11. **Stale sibling docs.** `docs/orchestrator.md` still describes deleted modules (`policy.py`, `plateau.py`, `error_*.py`) and the removed plateau / `Error_Tracking` path. Treat it as historical; this file is the methodology source of truth.

---

## References

[1] S. Kajita et al., "Biped walking pattern generation by using preview control of zero-moment point," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2003, pp. 1620–1626.

[2] J. Englsberger, C. Ott, M. A. Roa, A. Albu-Schäffer, and G. Hirzinger, "Bipedal walking control based on capture point dynamics," in *Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS)*, 2011, pp. 4420–4427.

[3] J. Englsberger, C. Ott, and A. Albu-Schäffer, "Three-dimensional bipedal walking control based on divergent component of motion," *IEEE Trans. Robot.*, vol. 31, no. 2, pp. 355–368, 2015.

[4] J. Di Carlo, P. M. Wensing, B. Katz, G. Bledt, and S. Kim, "Dynamic locomotion in the MIT Cheetah 3 through convex model-predictive control," in *Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS)*, 2018, pp. 1–9.

[5] J.-P. Sleiman, F. Farshidian, M. V. Minniti, and M. Hutter, "A unified MPC framework for whole-body dynamic locomotion and manipulation," *IEEE Robot. Autom. Lett.*, vol. 6, no. 3, pp. 4688–4695, 2021.

[6] A. Herzog, N. Rotella, S. Mason, F. Grimminger, S. Schaal, and L. Righetti, "Momentum control with hierarchical inverse dynamics on a torque-controlled humanoid," *Auton. Robots*, vol. 40, no. 3, pp. 473–491, 2016.

[7] P. M. Wensing, M. Posa, Y. Hu, A. Escande, N. Mansard, and A. Del Prete, "Optimization-based control for dynamic legged robots," *IEEE Trans. Robot.*, vol. 40, pp. 43–63, 2024.

[8] C. G. Atkeson, C. H. An, and J. M. Hollerbach, "Estimation of inertial parameters of manipulator loads and links," *Int. J. Robot. Res.*, vol. 5, no. 3, pp. 101–119, 1986.

[9] P. M. Wensing, S. Kim, and J.-J. E. Slotine, "Linear matrix inequalities for physically consistent inertial parameter identification: A statistical perspective on the mass distribution," *IEEE Robot. Autom. Lett.*, vol. 3, no. 1, pp. 60–67, 2018.

[10] G. Bledt, P. M. Wensing, S. Ingersoll, and S. Kim, "Contact model fusion for event-based locomotion in unstructured terrains," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2018, pp. 4399–4406.

[11] F. Jenelten, J. Hwangbo, F. Tresoldi, C. D. Bellicoso, and M. Hutter, "Dynamic locomotion on slippery ground," *IEEE Robot. Autom. Lett.*, vol. 4, no. 4, pp. 4170–4176, 2019.

[12] J. Tobin, R. Fong, A. Ray, J. Schneider, W. Zaremba, and P. Abbeel, "Domain randomization for transferring deep neural networks from simulation to the real world," in *Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS)*, 2017, pp. 23–30.

[13] X. B. Peng, M. Andrychowicz, W. Zaremba, and P. Abbeel, "Sim-to-real transfer of robotic control with dynamics randomization," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2018, pp. 3803–3810.

[14] J. Hwangbo et al., "Learning agile and dynamic motor skills for legged robots," *Sci. Robot.*, vol. 4, no. 26, Art. no. eaau5872, 2019.

[15] J. Lee, J. Hwangbo, L. Wellhausen, V. Koltun, and M. Hutter, "Learning quadrupedal locomotion over challenging terrain," *Sci. Robot.*, vol. 5, no. 47, Art. no. eabc5986, 2020.

[16] A. Kumar, Z. Fu, D. Pathak, and J. Malik, "RMA: Rapid motor adaptation for legged robots," in *Proc. Robot.: Sci. Syst. (RSS)*, 2021.

[17] I. Radosavovic, T. Xiao, B. Zhang, T. Darrell, J. Malik, and K. Sreenath, "Real-world humanoid locomotion with reinforcement learning," *Sci. Robot.*, vol. 9, no. 89, Art. no. eadi9579, 2024.

[18] N. Rudin, D. Hoeller, P. Reist, and M. Hutter, "Learning to walk in minutes using massively parallel deep reinforcement learning," in *Proc. Conf. Robot Learn. (CoRL)*, 2022, pp. 91–100.

[19] W. Zhao, J. P. Queralta, and T. Westerlund, "Sim-to-real transfer in deep reinforcement learning for robotics: A survey," in *Proc. IEEE Symp. Ser. Comput. Intell. (SSCI)*, 2020, pp. 737–744.

[20] A. Brohan et al., "RT-2: Vision-language-action models transfer web knowledge to robotic control," in *Proc. Conf. Robot Learn. (CoRL)*, 2023.

[21] M. J. Kim et al., "OpenVLA: An open-source vision-language-action model," in *Proc. Conf. Robot Learn. (CoRL)*, 2024.

[22] K. Black et al., "π0: A vision-language-action flow model for general robot control," arXiv:2410.24164, 2024.

[23] NVIDIA et al., "GR00T N1: An open foundation model for generalist humanoid robots," arXiv:2503.14734, 2025.

[24] M. Ahn et al., "Do as I can, not as I say: Grounding language in robotic affordances," in *Proc. Conf. Robot Learn. (CoRL)*, 2022.

[25] J. Liang et al., "Code as policies: Language model programs for embodied control," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2023, pp. 9493–9500.

[26] W. Huang et al., "Inner monologue: Embodied reasoning through planning with language models," in *Proc. Conf. Robot Learn. (CoRL)*, 2022.

[27] D. Shah, B. Osiński, B. Ichter, and S. Levine, "LM-Nav: Robotic navigation with large pre-trained models of language, vision, and action," in *Proc. Conf. Robot Learn. (CoRL)*, 2022.

[28] H. Yuan et al., "Being-0: A humanoid robotic agent with vision-language models and modular skills," arXiv:2503.12533, 2025.

[29] Y. Tang, W. Yu, J. Tan, H. Zen, A. Faust, and T. Harada, "SayTap: Language to quadrupedal locomotion," in *Proc. Conf. Robot Learn. (CoRL)*, 2023.

[30] D. Martinez-Baselga, O. de Groot, L. Knoedler, J. Alonso-Mora, L. Riazuelo, and L. Montano, "Hey robot! Personalizing robot navigation through model predictive control with a large language model," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2025.

[31] W. Yu et al., "Language to rewards for robotic skill synthesis," in *Proc. Conf. Robot Learn. (CoRL)*, 2023.

[32] R. Bommasani et al., "On the opportunities and risks of foundation models," arXiv:2108.07258, 2021.

[33] OpenAI, "GPT-4 technical report," arXiv:2303.08774, 2023.

[34] J. Wei et al., "Chain-of-thought prompting elicits reasoning in large language models," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2022.

[35] S. Yao et al., "ReAct: Synergizing reasoning and acting in language models," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2023.

[36] M. Nye et al., "Show your work: Scratchpads for intermediate computation with language models," arXiv:2112.00114, 2021.

[37] R. Sinha, A. Elhafsi, C. Agia, M. Foutter, E. Schmerling, and M. Pavone, "Real-time anomaly detection and reactive planning with large language models," in *Proc. Robot.: Sci. Syst. (RSS)*, 2024.

[38] Z. Liu, A. Bahety, and S. Song, "REFLECT: Summarizing robot experiences for failure explanation and correction," in *Proc. Conf. Robot Learn. (CoRL)*, 2023.

[39] Y. J. Ma et al., "Eureka: Human-level reward design via coding large language models," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2024.

[40] D. Kahneman, *Thinking, Fast and Slow*. New York, NY, USA: Farrar, Straus and Giroux, 2011.

[41] A. d'Avila Garcez and L. C. Lamb, "Neurosymbolic AI: The 3rd wave," *Artif. Intell. Rev.*, vol. 56, no. 11, pp. 12387–12406, 2023.

[42] Unitree Robotics, "unitree_rl_lab: Reinforcement learning environments for Unitree robots," GitHub repository. [Online]. Available: https://github.com/unitreerobotics/unitree_rl_lab (accessed Oct. 2026).

[43] D. Kim, J. Di Carlo, B. Katz, G. Bledt, and S. Kim, "Highly dynamic quadruped locomotion via whole-body impulse control and model predictive control," arXiv:1909.06586, 2019.

[44] M. Y. Galliker, N. Csomay-Shanklin, R. Grandia, A. J. Taylor, F. Farshidian, M. Hutter, and A. D. Ames, "Planar bipedal locomotion with nonlinear model predictive control: Online gait generation using whole-body dynamics," in *Proc. IEEE-RAS Int. Conf. Humanoid Robots (Humanoids)*, 2022.

[45] J. Pratt, J. Carff, S. Drakunov, and A. Goswami, "Capture point: A step toward humanoid push recovery," in *Proc. IEEE-RAS Int. Conf. Humanoid Robots (Humanoids)*, 2006, pp. 200–207.

[46] Unitree Robotics, "Unitree G1 humanoid agent," 2024. [Online]. Available: https://www.unitree.com/g1

[47] E. Todorov, T. Erez, and Y. Tassa, "MuJoCo: A physics engine for model-based control," in *Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS)*, 2012, pp. 5026–5033.

[48] B. Stellato, G. Banjac, P. Goulart, A. Bemporad, and S. Boyd, "OSQP: An operator splitting solver for quadratic programs," *Math. Program. Comput.*, vol. 12, no. 4, pp. 637–672, 2020.

[49] "wb_humanoid_mpc: Whole-body model predictive control for humanoid robots," GitHub repository. [Online]. Available: https://github.com/manumerous/wb_humanoid_mpc (accessed Oct. 2026).

[50] X. Xiong and A. Ames, "3-D underactuated bipedal walking via H-LIP based gait synthesis and stepping stabilization," *IEEE Trans. Robot.*, vol. 38, no. 4, pp. 2405–2425, 2022.

[51] Y. Gong and J. W. Grizzle, "Zero dynamics, pendulum models, and angular momentum in feedback control of bipedal locomotion," *J. Dyn. Syst., Meas., Control*, vol. 144, no. 12, 2022.

[52] J. Li and Q. Nguyen, "Force-and-moment-based model predictive control for achieving highly dynamic locomotion on bipedal robots," in *Proc. IEEE Conf. Decis. Control (CDC)*, 2021.

[53] M. Diehl, H. G. Bock, and J. P. Schlöder, "A real-time iteration scheme for nonlinear optimization in optimal feedback control," *SIAM J. Control Optim.*, vol. 43, no. 5, pp. 1714–1736, 2005.

[54] P. M. Wensing and D. E. Orin, "Generation of dynamic humanoid behaviors through task-space control with conic optimization," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2013, pp. 3103–3109.

[55] A. Escande, N. Mansard, and P.-B. Wieber, "Hierarchical quadratic programming: Fast online humanoid-robot motion generation," *Int. J. Robot. Res.*, vol. 33, no. 7, pp. 1006–1028, 2014.

[56] M. Khadiv, A. Herzog, S. A. A. Moosavian, and L. Righetti, "Walking control based on step timing adaptation," *IEEE Trans. Robot.*, vol. 36, no. 3, pp. 629–643, 2020.

[57] Y. Ding, C. Khazoom, M. Chignoli, and S. Kim, "Orientation-aware model predictive control with footstep adaptation for dynamic humanoid walking," in *Proc. IEEE-RAS Int. Conf. Humanoid Robots (Humanoids)*, 2022.

[58] A. De Luca and R. Mattone, "Sensorless robot collision detection and hybrid force/motion control," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2005, pp. 999–1004.

[59] S. Haddadin, A. De Luca, and A. Albu-Schäffer, "Robot collisions: A survey on detection, isolation, and identification," *IEEE Trans. Robot.*, vol. 33, no. 6, pp. 1292–1312, 2017.

[60] F. Flacco, A. Paolillo, and A. Kheddar, "Residual-based contacts estimation for humanoid robots," in *Proc. IEEE-RAS Int. Conf. Humanoid Robots (Humanoids)*, 2016, pp. 409–415.

[61] R. Featherstone, *Rigid Body Dynamics Algorithms*. New York, NY, USA: Springer, 2008.

[62] M. Bloesch et al., "State estimation for legged robots: Consistent fusion of leg kinematics and IMU," in *Proc. Robot.: Sci. Syst. (RSS)*, 2012.

[63] R. Hartley, M. Ghaffari, R. M. Eustice, and J. W. Grizzle, "Contact-aided invariant extended Kalman filtering for robot state estimation," *Int. J. Robot. Res.*, vol. 39, no. 4, pp. 402–430, 2020.

[64] M. Camurri et al., "Probabilistic contact estimation and impact detection for state estimation of quadruped robots," *IEEE Robot. Autom. Lett.*, vol. 2, no. 2, pp. 1023–1030, 2017.

[65] M. Focchi, V. Barasuol, M. Frigerio, D. G. Caldwell, and C. Semini, "Slip detection and recovery for quadruped robots," in *Robotics Research* (Springer Proc. Adv. Robot.). Cham, Switzerland: Springer, 2018.

[66] C. Sferrazza, D.-M. Huang, X. Lin, Y. Lee, and P. Abbeel, "HumanoidBench: Simulated humanoid benchmark for whole-body locomotion and manipulation," in *Proc. Robot.: Sci. Syst. (RSS)*, 2024.

[67] J. L. Bentley and A. C.-C. Yao, "An almost optimal algorithm for unbounded searching," *Inf. Process. Lett.*, vol. 5, no. 3, pp. 82–87, 1976.

[68] E. B. Wilson, "Probable inference, the law of succession, and statistical inference," *J. Amer. Statist. Assoc.*, vol. 22, no. 158, pp. 209–212, 1927.

[69] H. Xue et al., "LeVERB: Humanoid whole-body control with latent vision-language instruction," arXiv:2506.13751, 2025.

[70] A.-C. Cheng et al., "NaVILA: Legged robot vision-language-action model for navigation," arXiv:2412.04453, 2024.

[71] J. Englsberger, T. Koolen, S. Bertrand, J. Pratt, C. Ott, and A. Albu-Schäffer, "Trajectory generation for continuous leg forces during double support and heel-to-toe shift based on divergent component of motion," in *Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS)*, 2014, pp. 4022–4029.

[72] R. J. Griffin, G. Wiedebach, S. Bertrand, A. Leonessa, and J. Pratt, "Walking stabilization using step timing and location adjustment on the humanoid robot, Atlas," in *Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS)*, 2017, pp. 667–673.

[73] R. J. Griffin, G. Wiedebach, S. Bertrand, A. Leonessa, and J. Pratt, "Straight-leg walking through underconstrained whole-body control," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2018.

[74] S. Caron, A. Kheddar, and O. Tempier, "Stair climbing stabilization of the HRP-4 humanoid robot using whole-body admittance control," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2019, pp. 277–283.

[75] S. Kajita, M. Morisawa, K. Miura, S. Nakaoka, K. Harada, K. Kaneko, F. Kanehiro, and K. Yokoi, "Biped walking stabilization based on linear inverted pendulum tracking," in *Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS)*, 2010, pp. 4489–4496.

[76] M. Murooka et al., "BaselineWalkingController: Humanoid walking controller with various baseline methods," GitHub repository (isri-aist). [Online]. Available: https://github.com/isri-aist/BaselineWalkingController (accessed Nov. 2026).

[77] B. Faverjon and P. Tournassoud, "A local based approach for path planning of manipulators with a high number of degrees of freedom," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 1987, pp. 1152–1159.

[78] A. Criminisi, I. Reid, and A. Zisserman, "Single view metrology," *Int. J. Comput. Vis.*, vol. 40, no. 2, pp. 123–148, 2000.
