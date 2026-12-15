# Plan: Absent Attended Percepts from Top-Down Attention

Status: **reviewed draft — open questions resolved (§8); renamed from `NullMessage` / null observations to `AbsentAttendedPercept`.**

Related future-work items:
- `docs/future-work/learning-module-improvements/use-off-object-observations.md`
- `docs/future-work/learning-module-improvements/use-out-of-model-movements.md`

Related prior art: percept filtering in the `fate.attenzione` fork
(`AttentionSystem.filter_percepts`, which marks percepts outside the voxel grid as
location-only by clearing their `use_state`).

---

## 1. Goal

When an LM issues a hypothesis-testing goal, it is *expecting* to find a surface at
the goal location. If the sensor then observes nothing there, that prediction error
is currently discarded: the off-object percept is marked `process_features_in_lm=False`,
LMs only displace their hypotheses (`_displace_hypotheses`), and the motor system undoes
the jump.

This plan makes the expectation explicit (a **top-down** attention voxel) and turns a
missed expectation into an **absent attended percept** (`AbsentAttendedPercept`, which is
a `Percept` because it is a `Message` containing a location) that every LM processes as a
matching step. Hypotheses that predicted a surface at the attended location are punished;
hypotheses that predicted nothing there are left untouched (evidence "clamped").

The motivating case is `i` vs `ı`: after observing the stem, the GSG proposes testing
the dot location. On `ı` the sensor sees empty space (or something far away). With
plain off-object matching both hypotheses would be punished equally, because the sensed
location is far from both models. With an `AbsentAttendedPercept` located at the *attended*
voxel, only `i` predicts a surface there, so only `i` is punished.

Design principles taken from the request:
1. LM-proposed attention voxels carry a `top_down` tag.
2. Sensory input is filtered by the attention grid (like goals).
3. If no feature-carrying percept lands in any top-down voxel, the attention system
   emits an `AbsentAttendedPercept` located at the centre of the highest-weight top-down
   voxel, regardless of whether percepts landed in bottom-up voxels.
4. The absent attended percept goes to all LMs, which are stepped (no gating by
   `on_object`).
5. Absent-attended-percept matching: no model node within `max_match_distance` of a
   hypothesis → no evidence change (clamped); a node within `max_match_distance` → the
   hypothesis is **removed** from the hypothesis space on that step (decision §8 Q4; this
   supersedes the original "−5 evidence and let burst sampling delete it next step").
6. No `AbsentAttendedPercept` is ever generated when there are no top-down voxels;
   existing behaviour is preserved there.

---

## 2. Current behaviour (what we are changing)

### 2.1 Monty step pipeline

```132:151:src/tbp/monty/frameworks/models/abstract_monty_classes.py
    def _matching_step(
        self,
        ctx: RuntimeContext,
        observations: Observations,
        proprioceptive_state: ProprioceptiveState,
    ):
        ...
        self.aggregate_sensory_inputs(ctx, observations, proprioceptive_state)
        self._step_learning_modules(ctx)
        self._vote()
        self._pass_goals()
        self._step_motor_system(ctx, observations, proprioceptive_state)
```

The attention system is only stepped inside `_pass_goals`, *after* LMs have been
stepped, and only filters goals:

```310:313:src/tbp/monty/frameworks/models/monty_base.py
        regions = [sm.propose_region() for sm in self.sensor_modules]
        regions.extend([lm.propose_region() for lm in self.learning_modules])

        self._goals = self._attention_system.step(self._goals, regions)
```

Important consequence for timing: the grid that exists when step *t+1*'s percepts
arrive is the grid produced at the end of step *t*, i.e. it already contains the
voxel for the goal the motor system just executed. This is exactly the grid we want to
test percepts against, so no re-ordering of the pipeline is required — we only need to
add a percept-attention stage between `aggregate_sensory_inputs` and
`_step_learning_modules`.

### 2.2 Where the LM goal becomes an attention voxel

```584:591:src/tbp/monty/frameworks/models/graph_matching.py
    def propose_region(self) -> AttentionRegion:
        """Returns attention region that ensures proposed goals can be attended to."""
        if self._goals:
            return AttentionRegion.uniform(
                locations=np.array([goal.location for goal in self._goals]),
                weight=AttentionRegion.MAX_WEIGHT,
            )
        return AttentionRegion.empty()
```

This is where the `top_down` tag is introduced.

### 2.3 Off-object gating today

- `ObservationProcessor.process` sets `process_features_in_lm = on_object and valid_signals`
  (`sensor_modules.py` L245-254), and an off-object percept has `morphological_features == {"on_object": 0.0}`.
- `MontyBase._combine_inputs` drops percepts with `pass_message=False` (only set on motor-only steps).
- `is_location_only_step` (`runtime.py` L18-27) is true when no SM percept has `process_features_in_lm`.
- `EvidenceGraphLM.matching_step` then only calls `_displace_hypotheses` and returns
  (`learning_module.py` L359-361). No buffer append, no stats, `lm_processed=False`, so the
  experiment does not count a matching step (`monty_experiment.py` `_should_update_step_counter`).
- The motor system receives the *raw* first SM percept (`monty_base.py` L325) and `JumpToGoal._maybe_undo`
  undoes the jump when `not percept.get_on_object()` (`motor_policies.py` L721-737).

Because LMs are stepped before the motor system within a step, the absent attended
percept can be processed in the same step in which the jump is undone — satisfying point
(c) of the request without touching the undo logic.

### 2.4 Evidence update today

`DefaultHypothesesDisplacer._calculate_evidence_for_new_locations` returns -1 for hypotheses with
no node inside `max_match_distance` (`hypotheses_displacer.py` L331-338). The
absent-attended-percept path must *not* reuse this: for an absent attended percept, "no node
nearby" is the clamped case (0 change), and "node nearby" is the punished case.

### 2.5 Grid representation

`VoxelGrid` is a pandas frame indexed by `(x, y, z)` with a single `weight` column
(`voxel_grid.py`). `validate_dataframe`, `encode_voxel_grid`, `Union`, `LinearWeightDecay`,
and `_pool_weights` all assume that single column.

---

## 3. Design overview

New per-step flow (changes in **bold**):

```
aggregate_sensory_inputs
  ├─ SM.step() ──────────────────────────► raw percepts  (kept for the motor system)
  └─ **attention_system.attend(raw percepts)** ──► LM percepts
        │  grid = grid from previous _pass_goals
        │  if grid has positive top-down voxels:
        │     hit = any feature-carrying percept whose voxel is a top-down voxel
        │     consume those top-down voxels (clear tag)
        │     if not hit: replace every SM percept with AbsentAttendedPercept(center of
        │                 max-weight top-down voxel, sender_id = that SM's id)
        │  else:
        │     apply PerceptFilter (bottom-up): percepts outside positive voxels become
        │     location-only (process_features_in_lm = False)
_step_learning_modules
  └─ **EvidenceGraphLM._absent_attended_percept_step** when inputs are AbsentAttendedPercepts
        displace hypotheses to the attended location, remove hypotheses that predict a
        surface there (burst-sampling updater), append to buffer (no features,
        on_object=False), update MLH/possible matches, step GSG, lm_processed = True
_vote                    (skipped for LMs whose last step was an absent-attended-percept step — see §4.6)
_pass_goals              (unchanged; LM regions now tagged top_down)
_step_motor_system       (unchanged; still sees the raw percept → JumpToGoal undoes)
```

---

## 4. Detailed changes

### 4.1 `tbp.monty.cmp`

**`AttentionRegion`** gains an optional per-location boolean array:

```python
@dataclass(frozen=True)
class AttentionRegion:
    locations: npt.NDArray[np.floating]   # (N, 3)
    weights: npt.NDArray[np.floating]     # (N,)
    top_down: npt.NDArray[np.bool_]       # (N,), default all False
```

- `__post_init__` coerces/validates shape `(N,)`; if omitted, fills with `False`.
- `uniform(locations, weight, top_down: bool = False)`.
- `concat` concatenates `top_down` too.
- `empty()` returns an empty bool array.

**`AbsentAttendedPercept(Message)`** — a CMP percept (`Message` containing a location)
that says "no surface is here":

```python
class AbsentAttendedPercept(Message):
    """Percept representing the absence of a surface at an attended location.

    This is a percept (a Message containing a 3D location) emitted by the
    attention system when a top-down expectation was not met. Carries the
    attended location but no morphological or non-morphological features.
    """
    def __init__(self, location, sender_id, confidence=1.0, info=None):
        self.info = info or {}      # e.g. {"voxel": (x, y, z), "weight": w, "source": "attention"}
        super().__init__(
            location=location,
            morphological_features={},
            non_morphological_features={},
            confidence=confidence,
            pass_message=True,
            sender_id=sender_id,
            sender_type="SM",         # stands in for the SM channel it replaces
            process_features_in_lm=True,
        )
        self._semantic_id = 0        # `_set_stepwise_targets` reads this

    def is_absent_attended_percept(self) -> bool: return True
    def get_on_object(self) -> bool: return False
    def _check_all_attributes(self): # location shape (3,), confidence in [0,1], sender_id str
```

and `Message.is_absent_attended_percept()` returns `False`. Rationale for the chosen flags:

- `pass_message=True` so `_combine_inputs` lets it through.
- `process_features_in_lm=True` so `is_location_only_step` is `False` and
  `_step_learning_modules` records `lm_processed=True` without special-casing; the LM detects
  the step explicitly via `is_absent_attended_percept_step` (below) *before* looking at features.
- `sender_type="SM"` and `sender_id=<replaced SM id>` so `is_from_sm()`, `location_mean`,
  `_add_displacements`, the buffer's channel bookkeeping and `sm_to_lm_matrix` routing keep working
  and the absent-attended-percept rule can be evaluated against the correct input-channel graph.
- `morphological_features={}` (not `None`) so the few places that iterate the dict without
  checking (`buffer.append`, `_select_features_to_use`, `__repr__`) do not need guards; the
  explicit absent-attended-percept path never calls the feature-matching code anyway.

`runtime.py` gains:

```python
def is_absent_attended_percept_step(percepts: Sequence[Message]) -> bool:
    """True if any SM percept is an AbsentAttendedPercept."""
```

Also register a `BufferEncoder` for `AbsentAttendedPercept` (the buffer stores `input_percepts`).

### 4.2 `tbp.monty.attention.voxel_grid`

Add a `top_down` boolean column alongside `weight`.

- `voxelize_and_bin_points(voxel_size, points, weights, top_down)` → frame with
  `voxel`, `weight`, `top_down` columns.
- `VoxelGrid.__init__/from_pandas/validate_dataframe`: `top_down` column required
  (default `False` if absent, so existing callers/tests keep working).
- New helpers:
  - `top_down_voxels() -> pd.DataFrame` — rows with `top_down & weight > 0`.
  - `voxel_centers(index) -> (V, 3)` — `(idx + 0.5) * voxel_size`.
  - `clear_top_down(index)` — consume evaluated expectations (keeps the voxel and its weight,
    so goal filtering is unaffected).
  - `top_down_at_points(points) -> (N,) bool` — exact voxel membership via the existing
    `voxelize_points` + index lookup (decision §8 Q3: no dilation/tolerance in v1).
- `encode_voxel_grid` includes `top_down`.

Pooling and merging:

- `DefaultAttentionSystem._pool_weights` pools `weight` with the existing `WeightPooler` and
  `top_down` with `any`.
- `Union` already uses `combine_first` on the whole frame, so `grid_b`'s `top_down` wins on
  overlap and `grid_a`'s is kept elsewhere. One rule to decide explicitly: if a voxel was
  top-down last step and is re-proposed bottom-up this step, the fresh proposal wins
  (tag cleared). That is the natural `Union` semantics and also what we want (the expectation
  is only live for the step after it was issued).
- `LinearWeightDecay`/`expire` are unchanged (they only touch `weight`).

### 4.3 `tbp.monty.attention.attention_system`

Extend the protocol:

```python
class AttentionSystem(Protocol):
    def step(self, goals, regions) -> list[Goal]: ...
    def attend(self, percepts: Sequence[Message]) -> list[Message]: ...   # NEW
    def reset(self) -> None: ...
    def state_dict(self) -> Memento: ...
```

`NoopAttentionSystem.attend` returns the percepts unchanged, so experiments without an
attention system are byte-for-byte unaffected.

`DefaultAttentionSystem` gets two new injectable components (mirroring `GoalFilter`):

- `PerceptFilter` protocol in a new `attention/percept_filter.py`:
  - `NoopPerceptFilter` — pass-through.
  - `HardPerceptFilter` — port of the fork's `filter_percepts`: if the grid is non-empty, a
    feature-carrying SM percept whose location is not inside a positively-weighted voxel is
    downgraded to location-only (`process_features_in_lm=False`). Percepts without a location or
    already location-only are untouched. Same "all inhibited" escape hatch as `HardGoalFilter`.
- `AbsentAttendedPerceptPolicy` (new `attention/absent_attended_percept.py`), with a
  `TopDownAbsentAttendedPerceptPolicy` implementation:

```python
def __call__(self, grid: VoxelGrid, percepts: Sequence[Message]) -> list[Message] | None:
    td = grid.top_down_voxels()                        # positive weight only
    if td.empty: return None                           # → fall through to PerceptFilter
    feature_percepts = [p for p in percepts if p.is_from_sm() and p.process_features_in_lm]
    hit = grid.top_down_at_points([p.location for p in feature_percepts]).any()   # exact voxel
    telemetry.record(td, hit, ...)
    grid.clear_top_down(td.index)                      # consume, hit or miss
    if hit: return None
    target = td["weight"].idxmax()                     # highest-weight top-down voxel
    center = grid.voxel_centers([target])[0]
    return [AbsentAttendedPercept(center, sender_id=p.sender_id, info=...) for p in percepts if p.is_from_sm()]
```

`DefaultAttentionSystem.attend(percepts)`:

```python
absent_percepts = self._absent_attended_percept_policy(self._grid, percepts)
if absent_percepts is not None:
    return absent_percepts
return self._percept_filter(self._grid, percepts)
```

Telemetry: `AttentionSystemTelemetry` gains `absent_attended_percept(step_info)` and
`percept_filtering(filtered_sender_ids)` so the detailed loggers can show when/where absent
attended percepts fired (needed for the visualisations in §6).

Notes:
- `attend` must *not* be called on motor-only steps (the percepts carry `pass_message=False`
  and the surface agent may take several such steps between a jump and its next LM step).
- Only voxels with `weight > 0` count as expectations. A goal that landed in an inhibited voxel
  was filtered out by `HardGoalFilter` and never executed, so it must not produce an
  `AbsentAttendedPercept`.
- Hit detection is exact voxel membership (§8 Q3). With `voxel_size=0.005` this is strict relative
  to jump landing error and centre-pixel location noise; the integration test (§6.3) should report
  the hit/miss ratio on successful jumps so we can revisit (e.g. one-voxel dilation) if on-object
  landings are frequently classified as misses.
- Tagging happens for all goals the LMs proposed. With multiple LMs proposing goals in the same
  step only one is executed by `DistantPolicySelector`; the others' voxels would produce a
  spurious miss. v1 accepts this (the hypothesis-testing benchmarks use one LM); the clean fix is
  motor-system feedback about which goal was pursued, which is noted as follow-up work in §7.

### 4.4 Monty wiring

`MontyBase`:

- `aggregate_sensory_inputs`: keep `self.sensor_module_outputs` as the raw SM outputs (motor
  system input) and add `self._attended_percepts = self._attention_system.attend(outputs)`
  when not a motor-only step (otherwise `= outputs`).
- `_collect_inputs_to_lm` reads from `self._attended_percepts`.
- `_step_motor_system` continues to pass `self.sensor_module_outputs[0]` so `JumpToGoal` still
  sees `on_object=False` and undoes the jump after the LMs have processed the absent attended
  percept.

`MontyForGraphMatching._step_learning_modules`:

- `lm_processed = not is_location_only_step(inputs)` already yields `True` for
  absent-attended-percept steps given the `AbsentAttendedPercept` flags; add an explicit
  `or is_absent_attended_percept_step(inputs)` for clarity.
- `_set_stepwise_targets`: an `AbsentAttendedPercept` has `_semantic_id = 0`, which maps to the
  existing `"no_label"` fallback; log `"absent_attended_percept"` instead so it is visible in
  stats.
- `_combine_inputs`: when the SM inputs are absent attended percepts, drop LM-to-LM inputs for
  that step (a higher-level LM should treat the step as an absent-attended-percept step, not mix
  an absent SM channel with a real LM channel).

`GraphLM.propose_region`: `AttentionRegion.uniform(locations, MAX_WEIGHT, top_down=True)`.

### 4.5 `EvidenceGraphLM` absent-attended-percept step

```python
def matching_step(self, ctx, percepts):
    if is_absent_attended_percept_step(percepts):
        self._absent_attended_percept_step(ctx, percepts)
        return
    if is_location_only_step(percepts):
        self._displace_hypotheses(percepts)
        return
    ...
```

`_absent_attended_percept_step`:

1. `first_movement_detected = self._agent_moved_since_reset()`. If the buffer is empty (no prior
   observation) there are no hypotheses to update; still append to the buffer and stats and return.
2. `buffer_data = self._add_displacements(percepts)`; `buffer.append(buffer_data)`;
   `buffer.append_input_percepts(percepts)`. With `morphological_features={}` the buffer stores the
   location, `on_object=False`, and no feature rows (the existing NaN padding in
   `_add_attr_to_feature_buffer`/`get_all_features_on_object` keeps indices aligned). Because the
   step is `on_object=False`, `get_all_locations_on_object`/`get_infos_for_graph_update` exclude it,
   so **absent attended percepts are never learned into a graph** (gotcha #2 of the future-work doc).
3. For each `graph_id` (same threading pattern as `_update_possible_matches`, but *without* entering
   the updater's context manager so burst-sampling steps are not consumed):
   - `displaced = hypotheses_updater.displace_hypotheses(hyps, displacement, graph_id)`
   - `updated, telemetry = hypotheses_updater.process_absent_attended_percept(displaced, graph_id, input_channel=absent_percept.sender_id)`
4. `possible_matches = _threshold_possible_matches()`, `previous_mlh/current_mlh` update,
   `no_match` terminal state if empty — same as the regular path.
5. `gsg.step(ctx, percepts)` — needed so `goal_state_achieved`/`matching_step_when_output_goal_set`
   bookkeeping advances. `_check_input_matches_sensory_prediction` only compares locations so it works
   with an `AbsentAttendedPercept`. The evidence GSG will not propose a new goal here because
   `min_post_goal_success_steps` has not elapsed.
6. `collect_stats_to_save()` + `buffer.update_stats(...)`; additionally append
   `absent_attended_percept_steps: True` (and `False` on regular steps) to `buffer.stats` for
   analysis.
7. Prediction-error telemetry: set `mlh_prediction_error = 1.0` if the (pre-update) MLH was removed,
   `0.0` if it was clamped, so `_append_mlh_prediction_error_to_stats` keeps working.
8. Voting: record that this LM's last step was an absent-attended-percept step; `send_out_vote`
   returns `None` for it (§8 Q5).

`buffer.last_location` is advanced to the attended location by `append`, so the next step (after the
jump is undone) computes its displacement from the attended location — path integration stays
consistent.

### 4.6 Hypotheses updaters

Protocol addition (`hypotheses_updater.py`):

```python
def process_absent_attended_percept(
    self, hypotheses: Hypotheses, graph_id: str, input_channel: str
) -> tuple[Hypotheses | None, HypothesesUpdateTelemetry]:
    """Apply the absent-attended-percept rule to already-displaced hypotheses.

    Hypotheses with a stored node of `input_channel` within max_match_distance of their
    location predicted a surface that was not observed and are removed. All other
    hypotheses are returned unchanged (evidence clamped). Returns None if
    input_channel is not stored in the graph.
    """
```

Shared helper on `DefaultHypothesesDisplacer`:

```python
def predicts_surface(self, hypotheses, graph_id, input_channel) -> npt.NDArray[np.bool_]:
    graph = self.graph_memory.get_graph(graph_id, input_channel)
    dists = graph.find_nearest_neighbors(hypotheses.locations, num_neighbors=1, return_distance=True)
    return dists <= self.max_match_distance          # (H,)
```

Euclidean nearest-node distance is used deliberately (no pose vectors are available to drive
`custom_distances`). Note this reuses the same `max_match_distance` radius that regular matching
uses to decide whether a hypothesis is "on the model".

**`BurstSamplingHypothesesUpdater.process_absent_attended_percept`** (the only updater that
implements the rule — §8 Q7):

1. Run the slope-based deletion selection exactly as `update_evidence` does
   (`_sample_count` with no burst, `_sample_existing_hypotheses`), so hypotheses that were already
   below `deletion_trigger_slope` are dropped as they would be on any step.
2. **No new hypotheses are sampled** (there are no features to initialise from, and bursts are not
   consumed because the LM does not enter the updater's context manager on absent-attended-percept
   steps).
3. `mask = predicts_surface(retained, graph_id, input_channel)`; remove those hypotheses from the
   `Hypotheses` arrays and from the tracker (`tracker.remove_hyp`) — **forced removal regardless of
   slope or age** (§8 Q4).
4. `tracker.update(surviving.evidence, num_channels=1)` with unchanged evidence values. Survivors'
   evidence is clamped (0 diff), which slightly lowers their slope; this is intentional and matches the
   OOMM doc's "a hypothesis that stays out of the model too long is eventually deleted by its slope".
   It is a one-step effect per jump, so negligible in practice, but it is the one place where "clamped"
   is not perfectly neutral — flagging it so it is a conscious choice.
5. Telemetry: `removed_ids` includes both slope-removed and absent-attended-percept-removed ids
   (with a separate `absent_attended_percept_removed_ids` field), `mlh_prediction_error` as in §4.5.

Consequences worth noting:
- If *every* hypothesis of a graph predicted a surface, that graph's hypothesis space becomes empty;
  `evidence_for_each_graph` then excludes it and it drops out of `possible_matches`. The next burst
  (triggered by `max_slope <= burst_trigger_slope`) can re-sample it if later observations support it,
  so this is recoverable — the usual burst-sampling semantics.
- Penalty parameter: `absent_attended_percept_penalty`.

**`DefaultHypothesesUpdater.process_absent_attended_percept`**: not supported. It logs a warning
once per episode and returns the (displaced) hypotheses unchanged, so an experiment that combines the
absent-attended-percept attention policy with the default updater degrades to "displace only" rather
than crashing mid-benchmark. The LM also logs at construction when it receives a non-burst updater,
pointing at this limitation. (Alternative, if preferred during review: raise a clear error at the
first absent attended percept.)

### 4.7 Motor system

No changes required for the distant agent: `JumpToGoal._maybe_undo` runs after the LM step and
still receives the raw percept. The jump is undone on the same step the absent attended percept was
processed, so Monty moves back onto the object next step as today (point (c)).

Surface agent: `SurfacePolicy` inserts motor-only steps after a jump (touch/orient). `attend` is
skipped on those, and the top-down voxel persists (weight 1.0 → 0.9 → …) until the first non-motor-only
step. Verified in a test but otherwise treated as secondary for v1.

### 4.8 Logging / telemetry

- Attention telemetry: per step, `absent_attended_percept` events (`voxel`, `center`, `weight`,
  `hit`) and `percept_filtering` (sender ids downgraded).
- Buffer stats: `absent_attended_percept_steps` list; `lm_processed_steps` is `True` on
  absent-attended-percept steps, so `matching_steps` increments and the detailed loggers see a
  normal matching step.
- Sanity check `logging_utils.py` / `graph_matching_loggers.py` consumers that pair
  `buffer.locations` with per-channel features — they already handle NaN-padded channels for
  off-object/hierarchical cases, but this adds a new way for `features[channel]` to be shorter than
  `locations` for the *first* SM channel (see `get_current_pose`'s warning path).
- `send_out_vote` uses `buffer.get_current_pose("first")`, which needs pose vectors. After an
  absent-attended-percept step the last pose vectors are from the previous on-object step. Proposal:
  an LM whose last step was an absent-attended-percept step returns `vote = None` (no new sensed
  pose to anchor a vote), using the new `absent_attended_percept_steps` stat. Alternative in §8.

### 4.9 Configuration

- `conf/monty/attention_system/default.yaml` keeps today's behaviour (`NoopPerceptFilter`, no
  absent-attended-percept policy) so the cows benchmarks are unchanged.
- New `conf/monty/attention_system/absent_attended_percepts.yaml` wiring
  `TopDownAbsentAttendedPerceptPolicy` (+ optional `HardPerceptFilter`).
- LM: the absent-attended-percept rule is only active with a `burst_sampling_*` hypotheses-updater
  config.
- Test configs under `conf/experiment/test/evidence_lm/` (see §6).

---

## 5. Worked timeline: hypothesis-testing jump into the void

Step *t* (on the stem of `ı`):
1. LM matching step; GSG decides to test the dot location *g* of the `i` hypothesis.
2. `_pass_goals`: `GraphLM.propose_region` → `AttentionRegion.uniform([g], 1.0, top_down=True)`;
   grid gets voxel `V(g)` with `weight=1.0, top_down=True`; `HardGoalFilter` keeps the goal;
   `DistantPolicySelector` → `JumpToGoal` emits `SetAgentPose`/`SetSensorRotation`.

Step *t+1* (sensor now looks along the hypothesised normal through *g*):
1. SM: centre pixel is off object → percept with far-away location, `process_features_in_lm=False`.
2. `attend`: `V(g)` is a positive top-down voxel; no feature-carrying percept near it → **miss**;
   tag cleared; LM inputs replaced by `AbsentAttendedPercept(center(V(g)), sender_id="patch")`.
3. `EvidenceGraphLM._absent_attended_percept_step`: displacement = `center(V(g)) − last_location`;
   hypotheses displaced; `i` hypotheses at the correct pose now sit within `max_match_distance`
   of the dot node → **removed**; `ı` hypotheses have no node near their displaced location →
   unchanged. Buffer appended (`on_object=False`), `lm_processed=True`. MLH is now `ı`.
4. `_vote`: this LM votes `None` this step.
5. `_pass_goals`: GSG emits no goal (`min_post_goal_success_steps`), LM region empty.
6. Motor: `JumpToGoal._maybe_undo(raw percept)` → off object → undo actions.

Step *t+2*: back on the stem; regular step; displacement is taken from `center(V(g))`, so the
surviving hypotheses re-align with the model and continue to accumulate evidence.

Variant: the ray through *g* hits the stem of `ı` (or a background object) instead of empty space.
The percept is on-object but outside `V(g)` → still a **miss** → absent attended percept processed
as above; the real observation at the far location is not processed this step (see §8 Q1).
`JumpToGoal` does *not* undo (it only checks `on_object`), so step *t+2* continues from the new
location.

---

## 6. Testing plan

### 6.1 Unit tests

`tests/unit/cmp_test.py`
- `AttentionRegion` with/without `top_down`; `concat`/`uniform` propagate it; validation errors.
- `AbsentAttendedPercept`: flags, `is_absent_attended_percept`, `get_on_object() is False`,
  attribute checks, encoder.

`tests/unit/attention/`
- `voxel_grid_test.py`: `top_down` column pooling (`any`), `Union` tag semantics, `top_down_voxels`
  ignores non-positive weights, `voxel_centers`, `clear_top_down`, encode round-trip.
- `percept_filter_test.py`: Noop; Hard — empty grid passes all; outside/negative voxel → location-only;
  location-only percepts untouched; all-inhibited escape.
- `absent_attended_percept_test.py`: no top-down voxels → `None`; hit (same voxel) → `None` and tag
  consumed; miss → one `AbsentAttendedPercept` per SM percept with the max-weight voxel centre and
  the SM's `sender_id`; miss despite percept in a bottom-up voxel; motor-only step not evaluated;
  hypothesis-style property tests reusing `tests/unit/attention/strategies.py`.
- `attention_system_test.py`: `attend` end-to-end with `DefaultAttentionSystem`; `Noop.attend` identity.

`tests/unit/runtime_test.py`: `is_absent_attended_percept_step`.

`tests/unit/frameworks/models/evidence_matching/`
- `hypotheses_displacer_test.py`: `predicts_surface` — node within `max_match_distance` → `True`;
  none → `False`; exact-boundary distance; multi-channel graph only consults `input_channel`.
- `burst_sampling_test.py`: `process_absent_attended_percept` removes exactly the predicting
  hypotheses (regardless of age/slope), keeps survivors' evidence unchanged, does not sample new
  hypotheses, keeps tracker size in sync (`remove_hyp` + `update`), does not consume burst steps,
  telemetry `absent_attended_percept_removed_ids`; all-hypotheses-removed → empty `Hypotheses` and
  later burst re-samples.
- `hypotheses_updater_test.py`: `DefaultHypothesesUpdater.process_absent_attended_percept` is a
  warned no-op.
- `evidence_lm_test.py`: `_absent_attended_percept_step` appends to buffer without features, sets
  `on_object=False`, advances `last_location`, updates MLH, keeps `get_all_locations_on_object` free
  of the absent location, GSG stats advance, `send_out_vote` returns `None` after an
  absent-attended-percept step.

`tests/unit/frameworks/models/` (Monty wiring, using `fakes/`)
- `_attended_percepts` vs `sensor_module_outputs` separation; motor system still gets the raw percept;
  LM inputs replaced; `lm_processed=True` on absent-attended-percept steps; `_combine_inputs` drops
  LM-to-LM inputs on absent-attended-percept steps; no `attend` on motor-only steps.

### 6.2 Synthetic `i` vs `ı` test (with visualisation)

Built on `BaseGraphTest`-style fake `Message` objects (no simulator):

- `ı`: stem nodes `(0,0,0) … (0,3,0)`; `i`: same stem plus a dot node at `(0, 4.5, 0)` (gap larger than
  `max_match_distance`). Learn both into one `EvidenceGraphLM` configured with
  `BurstSamplingHypothesesUpdater` (extend `get_elm_with_fake_object` to learn a second object as
  `new_object1`).
- Inference on `ı`: feed the stem observations; assert both objects have (near-)equal MLH evidence.
  Then feed `AbsentAttendedPercept(location=(0, 4.5, 0))`:
  - every `i` hypothesis whose displaced location is within `max_match_distance` of the dot node is
    gone (hypothesis count for `i` drops by exactly that number);
  - every `ı` hypothesis is present with unchanged evidence;
  - MLH is now `ı`.
- Controls: an absent attended percept at a location neither predicts → no hypothesis removed
  anywhere; an absent attended percept on the stem → the aligned hypotheses of *both* objects are
  removed.
- Continue with stem observations afterwards and assert `ı` keeps accumulating evidence and converges.
- Visualisation (`tools/absent_attended_percept_demo/plot_i_vs_dotless_i.py`, run manually, not in CI):
  3-D scatter of both models, the hypothesis locations before/after the absent-attended-percept step
  (removed ones highlighted), the attended voxel, and evidence/hypothesis-count-over-steps curves
  for the two objects. Figures saved to an output dir for inclusion in the eventual docs/PR.

### 6.3 Integration tests

- `evidence_absent_attended_percept.yaml` (mujoco, distant agent, `DefaultAttentionSystem` with the
  absent-attended-percept policy, `EvidenceGoalGenerator` with a small
  `min_post_goal_success_steps`) + a test asserting that at least one `AbsentAttendedPercept`
  reached the LM, `matching_steps` counted it, the jump was undone on the same step, and the graph
  learned in training contains no absent locations.
- Regression: `evidence_off_object` and `five_lm_off_object` unchanged with `NoopAttentionSystem`.
- Benchmarks: run the hypothesis-testing distant-agent benchmark with the absent-attended-percept
  policy on/off and report `num_steps`/accuracy; the future-work doc anticipates a possible accuracy
  drop until OOMM handling matures, hence the opt-in config.

---

## 7. Edge cases, non-goals, follow-ups

- **Near-to-edge** surface movements: explicitly out of scope (request point d).
- **Multiple LMs proposing goals in one step**: only one is executed; the others' top-down voxels will
  register a miss. Follow-up: motor-system feedback on the pursued goal so only that expectation is live.
- **Surface agent / motor-only steps**: expectation persists across motor-only steps; evaluated at the
  first LM step. Not benchmarked in v1.
- **Hierarchical LMs**: higher-level LMs receive the `AbsentAttendedPercept` via the SM channel;
  LM-to-LM inputs dropped on absent-attended-percept steps. Output `pass_message` is already gated on
  `get_currently_on_object()` so an absent-attended-percept step does not propagate a stale MLH
  upward (OOMM doc "Other details").
- **Percept filtering default**: `HardPerceptFilter` is implemented but not enabled in `default.yaml`
  (would change cows benchmarks); enabling it is a separate decision.
- **Bottom-up absent attended percepts** (expectations from SM regions) are not part of this work.
- Docs to update on completion: `how-monty-works/attention-system.md` (PerceptFilter, top-down regions,
  absent attended percepts), `learning-module/evidence-based-learning-module.md`
  (absent-attended-percept matching rule), and the two future-work items (status / link to this
  mechanism).

---

## 8. Decisions (resolved during review)

1. **Percept landed on a surface but outside the top-down voxel** (e.g. the ray misses the dot and
   hits the stem or a background object): replace all SM percepts with the `AbsentAttendedPercept`
   and drop the real observation for that step. One LM update per Monty step.
2. **Lifetime of a top-down expectation**: consumed (tag cleared) after its first evaluation, hit or
   miss. Avoids a second, spurious absent attended percept on the step after the undo-jump.
3. **Hit test**: exact voxel membership. Revisit (one-voxel dilation) only if the integration test
   shows on-object landings being classified as misses.
4. **Punishment**: hypotheses that predict a surface at the attended location are force-removed on
   the absent-attended-percept step, regardless of evidence slope or age.
5. **Voting**: an LM does not vote on a step where it processed an `AbsentAttendedPercept`.
6. **Visualisation**: manual script under `tools/absent_attended_percept_demo/`, reusing the unit-test
   synthetic objects.
7. **Updater coverage**: `BurstSamplingHypothesesUpdater` only; `DefaultHypothesesUpdater` degrades
   to a warned no-op (displace only).

Remaining judgement calls made in this plan (not blocking, but flagged):
- Survivors' unchanged evidence is still pushed into the slope tracker on absent-attended-percept
  steps (§4.6 step 4).
- `HardPerceptFilter` is implemented but left disabled in the default attention config.
- Multi-LM goal proposals can register spurious misses until motor feedback exists (§4.3, §7).
