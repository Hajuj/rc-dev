"""Controller tunables in one place (B07; tuned by B32 and shipped as /weights/config.json).

Distances in metres in the robot base frame, heights above the tabletop unless noted.
`load_params(path)` overrides any subset from a JSON object; unknown keys are ignored.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path


ACT_BUDGET_S = 60.0  # EngineExchange dashboard, “Run rules · v7”, per repetition.
ACT_BUDGET_RESERVE_S = 15.0
ACT_CALL_LIMIT_S = 1.5
ACT_STEP0_LIMIT_S = 1.0


@dataclass(frozen=True)
class ControllerParams:
    # Motion
    max_joint_step_rad: float = 0.045   # per 50 ms step, under the 0.05 clamp
    cart_speed_mps: float = 0.25        # straight-line moves (descend, lift, lower)
    approach_height_m: float = 0.12     # pregrasp: above the grasp point
    carry_height_m: float = 0.22        # minimum TCP height while carrying
    carry_clearance_m: float = 0.04     # held part's lowest point above the fixture's top face while carrying
    retreat_height_m: float = 0.10
    # Grasp geometry: TCP offset above the point the finger pads should close on
    pad_center_below_tcp_m: float = 0.095
    min_tcp_height_m: float = 0.105     # lowest TCP height before the pads touch the table
    grasp_wait_steps: int = 10          # gripper closes in about 10 steps
    release_wait_steps: int = 14        # fully open before retreating, or a thin part is dragged out
    # A closed gripper reading at or below this held nothing
    empty_grip_reading: float = 0.10
    max_grasp_retries: int = 2
    # Release: part bottom this far above the tray floor
    release_clearance_m: float = 0.015
    tray_bolt_min_release_clearance_m: float = 0.005  # gap over the block after a head-clearance-raised pick
    # Nuts (B09). Closed on a nut, the lowest fingertip sits ~0.134 m below the TCP (grip probe, M24/M36).
    fingertip_below_tcp_m: float = 0.134
    pocket_fingertip_margin_m: float = 0.004  # fingertips this far above the fixture top with the nut seated
    pocket_release_gap_m: float = 0.002       # nut bottom above the pocket floor at release
    topple_height_frac: float = 0.7           # push a standing nut at this fraction of its height
    topple_standoff_m: float = 0.03           # start this far outside the near face
    topple_overtravel_m: float = 0.02         # end this far past the far face
    topple_speed_mps: float = 0.10
    settle_steps: int = 10                    # let a pushed part come to rest before re-reading the scene
    # ScenePolicy also waits for measured opening and joint arrival before starting the look.
    topple_camera_settle_steps: int = 1
    topple_relook_open_tolerance: float = 0.02
    topple_relook_wait_steps: int = 24
    # Close the empty gripper on the way to a push instead of before it (0 = before, as ever). Only when the first
    # part of the way is clear at every opening and stays this far above the push height until it has closed.
    topple_close_on_the_way: int = 1
    topple_close_min_height_m: float = 0.08
    topple_close_spare_steps: int = 4         # closed at least this long before that height is left
    topple_transit_finger_clearance_m: float = 0.002
    # A nut on edge that goes to the tray is gripped as it stands (policy/controller/nut_on_edge.py) once this
    # many pushes have left it on edge: 0 = at once, without a push; a large number = never.
    nut_edge_grasp_after_pushes: int = 99
    nut_edge_tip_clearance_m: float = 0.002   # fingertips above the table, closed on the nut's faces
    # Nuts let go on edge land where they are dropped and a second one stays balanced on the first: each tray
    # placement of the task gets its own spot along the tray, this far apart, at most this far from its middle.
    nut_edge_tray_spacing_m: float = 0.08
    nut_edge_tray_reach_m: float = 0.065
    # Bolts into holes (B08)
    bolt_grip_below_head_m: float = 0.017     # grasp point this far below the head (pad half-width 13.5 mm + margin)
    bolt_upright_min_tip_span_m: float = 0.039  # tip-to-grip span to keep the wrist mount clear at shallow seating
    # Pad half-width (13.5 mm) plus 1 mm: no part of a pad on the head. At 11 mm the M16x50 was gripped with
    # 2.5 mm of each pad on its head (pad-to-head load 88 N, bolt turned 6-7 degrees in the grip).
    bolt_upright_min_head_gap_m: float = 0.0145
    # A bolt gripped nearer its tip than bolt_upright_min_tip_span_m (the M16x50 now: 35.5 mm) is pushed less
    # deep into its hole by the difference, at every depth tried (10.5, 5.5 and 2.5 mm instead of 14, 9 and 6):
    # the gripper then comes exactly as low over the fixture as it did with the 39 mm span, so the same
    # headings stay clear of the block, and the bore guides the rest. 0 = full depth whatever the span.
    bolt_short_span_shallow_insert: int = 1
    bolt_insert_floor_depth_m: float = 0.002  # never release a bolt with less of its tip than this in the bore
    # A bolt standing (or leaning) on its head is gripped with the fingertips this far above its head: closed
    # on the shank they would otherwise end beside the wider head and hold the bolt by it (pad-to-head load
    # 69-101 N for every kit bolt). Negative = the fingertips may end beside the head, as before.
    bolt_head_clear_margin_m: float = 0.001
    fingertip_clear_tcp_m: float = 0.137      # lowest TCP height that keeps closed fingertips off the table
    pad_half_width_m: float = 0.0135          # finger pad half-extent along TCP x (bolt axis when upright)
    pad_fixture_margin_m: float = 0.005       # pads' lowest edge above the fixture top at release
    bolt_preinsert_above_m: float = 0.04      # tip this far above the top before the straight insert
    bolt_reorient_clearance_m: float = 0.06   # lowest bolt point above the fixture top while turning upright
    bolt_retreat_back_m: float = 0.06         # back off along -approach after release
    bolt_camera_retreat_rise_m: float = 0.025 # rise while backing off to clear the fixture with open pads
    bolt_motion_speed_mps: float = 0.25
    # 1 = lift the bolt_motion_speed_mps flange cap only on collision-checked empty-gripper clear moves
    # (high approach before grasp descent, and retreat after fingers clear the bolt); 0 = slow cap on all
    # bolt_hole moves (default). Never applies to descent, closing, release wait, first retreat, or slow_retry.
    bolt_slow_only_when_held: int = 0
    # 1 = also use max_joint_step_rad (0.045) instead of bolt_joint_step_rad (0.025) on those exact two
    # clear empty-gripper moves (PREGRASP approach and post-escape RETREAT rise); 0 = keep 0.025 (default).
    # Never applies to descent, held-bolt moves, escape/first retreat, or slow_retry.
    bolt_fast_empty_step: int = 0
    bolt_joint_step_rad: float = 0.025
    bolt_standing_grasp_fraction: float = 0.72
    bolt_lean_min_sin: float = 0.17
    bolt_lean_finger_room_m: float = 0.032
    bolt_lean_pad_hold_m: float = 0.0055
    bolt_lean_below_head_m: float = 0.006
    bolt_standing_preopen: float = 0.34
    bolt_pick_tilt_rad: float = 0.30
    bolt_pick_raise_m: float = 0.012
    bolt_tip_preopen: float = 0.25
    bolt_tip_max_shank_m: float = 0.016
    bolt_tip_finger_reach_m: float = 0.137
    bolt_tip_overlap_m: float = 0.018
    bolt_tip_outward_shift_m: float = 0.013
    bolt_tip_pitch_rad: float = 0.70
    bolt_pick_transit_finger_clearance_m: float = 0.01
    bolt_lay_clearance_m: float = 0.22
    bolt_lay_drop_m: float = 0.075
    bolt_lay_hover_m: float = 0.12
    bolt_lay_retreat_m: float = 0.06
    # When no heading works at the usual lay-down spot (beside the fixture on the bolt's side), spots round the
    # fixture are tried, this far apart and up to this many to either side, one per planning call.
    bolt_lay_spot_step_rad: float = 0.5236
    bolt_lay_spot_turns: int = 3
    bolt_lay_part_gap_m: float = 0.10         # such a spot keeps this far from every other part
    bolt_settle_laid_steps: int = 20
    bolt_heading_samples: int = 16
    bolt_insert_min_depth_m: float = 0.006
    bolt_insert_depth_step_m: float = 0.005
    bolt_slow_release_steps: int = 12
    bolt_hover_settle_steps: int = 12
    bolt_align_repeats: int = 3
    bolt_align_axis_tolerance: float = 0.998
    bolt_align_tip_tolerance_m: float = 0.002
    bolt_max_grip_shift_m: float = 0.025
    bolt_center_grasp_fraction: float = 0.43
    # A lying bolt whose pick with the fingers wide open has no clear descent (it lies close to the fixture) is
    # tried again with the fingers this far off the shank on either side. 0 = no such second try.
    bolt_narrow_pregrasp_margin_m: float = 0.02
    # 1 = each grasp tilt is tried wide open, then narrow, before the next tilt (so an upright narrow grasp is
    # preferred to a tilted wide one); 0 = every tilt wide open first, then every tilt narrow.
    bolt_upright_grasp_first: int = 0
    # Closed on the shank the fingertips reach deepest; a tilted grasp puts one of them several millimetres into
    # the table and the arm presses on it (measured 84-144 N). A grasp is raised by just as much as keeps the
    # fingertips from ending deeper than this.
    bolt_grip_table_interference_m: float = 0.0015
    bolt_short_grasp_fraction: float = 0.34
    bolt_max_insert_depth_m: float = 0.014
    bolt_fixture_wall_m: float = 0.004
    bolt_fixture_tray_height_m: float = 0.022
    bolt_collision_margin_m: float = 0.003
    insert_speed_mps: float = 0.10            # final straight insert
    # Where a held bolt really sits relative to the rigid-grasp estimate, in the TCP frame (y: closing, z: approach).
    # Measured against render_pose at the insert (M16/M24/M30): closing on the shank shifts it about 0.7 / 1.5 mm.
    bolt_held_offset_y_m: float = 0.0
    bolt_held_offset_z_m: float = 0.0
    # The same for near-head picks tilted by `bolt_pick_tilt_rad` (thick bolts): measured y +8.3 / z -1.6 mm off.
    bolt_held_tilted_offset_y_m: float = 0.0
    bolt_held_tilted_offset_z_m: float = 0.0
    # The servo lags the commanded target by ~0.1 s: hold this long so the arm stops before grasp / release.
    settle_before_grasp_steps: int = 4
    settle_over_seat_steps: int = 6
    settle_before_release_steps: int = 4
    # Bore and hex-pocket releases only (-1: same as above). A longer hold there lets the arm stop before the
    # fingers open, so the part does not drop off-centre; tray releases keep the short hold (no precision to gain).
    settle_before_precise_release_steps: int = -1
    # A camera look waits for the arm to stop before its frame is read. The move back from a look reads no frame,
    # so it does not wait (1 = wait there as well, as before); the controller's own lag check still applies.
    settle_after_look_return: int = 0
    # The opening survey pose is close to HOME and on its wrist branch, so the first pick is planned from there
    # instead of going back to HOME first (1 = go back, as before). Later looks always go back.
    return_after_survey: int = 0
    # Finger pads against the opening (policy/controller/pads.py): the fingertips move on an arc of this radius
    # about a point this far below the TCP and this far off the centre line; the command for a pad gap is a
    # quadratic in the gap (m).
    pad_arc_radius_m: float = 0.09982
    pad_arc_centre_depth_m: float = 0.03832
    pad_arc_centre_half_gap_m: float = -0.00055
    pad_opening_c0: float = 0.1277
    pad_opening_c1: float = 5.8317
    pad_opening_c2: float = 7.1968
    pad_thickness_m: float = 0.0075           # finger pad, face to back
    # Flat washer pinch at the ends of the 2F-140 pads, and controlled placement.
    washer_tip_clearance_m: float = 0.0016     # fingertips above the washer's underside once closed on its rim
    washer_descent_check_lift_m: float = 0.006  # the descent onto a washer is checked against the fixture down to
                                                # this far above the grasp (on the block the tips end just over it)
    washer_preclose_margin_m: float = 0.006    # the fast part of the closure stops the pads this far off the rim
    washer_preclose_steps: int = 4
    washer_close_steps: int = 8                # steps of the slow part of the closure (0: snap shut)
    washer_squeeze_m: float = 0.004            # the slow closure ends this far inside the rim
    washer_grip_settle_steps: int = 5          # fully closed and still before lifting
    # A washer no thicker than this (the 2.5-3 mm M12-M20 ones; the M33 is 5 mm) is held at the end of the slow
    # closure instead of fully closed: the full grip force squeezes a thin washer out from between the
    # fingertips. 0 = every washer is held fully closed.
    washer_light_grip_max_thickness_m: float = 0.004
    # ... and its rim is only 2.5-3 mm high: the fingertips come down to this far above its underside (the usual
    # clearance leaves 1.4 mm of rim to hold and the closing pads ride over it).
    washer_thin_tip_clearance_m: float = 0.0016
    washer_release_steps: int = 6              # steps of the slow release over a bore or a standing bolt
    washer_release_wait_steps: int = 6         # open and still after it, before the retreat
    washer_cart_speed_mps: float = 0.12        # onto the washer, and the last stretch down to a bore or a bolt
    washer_carry_speed_mps: float = 0.25       # lift, carry and the way down into the tray
    washer_settle_steps: int = 6
    washer_carry_clearance_m: float = 0.025
    washer_tray_clearance_m: float = 0.034
    washer_bore_clearance_m: float = 0.003     # washer underside above the top face at release: it lands flat
    washer_on_bolt_clearance_m: float = 0.008  # washer underside above a standing bolt's bearing face at release
    washer_bore_position_tol_m: float = 0.005  # venue WASHER_CENTRE_TOL
    washer_bore_max_retries: int = 2
    stack_cart_speed_mps: float = 0.08
    stack_rotate_step_rad: float = 0.03
    stack_drop_clearance_m: float = 0.004
    # 1 = a bolt through a washer over a bore goes in with the bolt-into-hole skill, 0 = with the stack skill.
    bolt_through_washer_by_insert: int = 1
    approach_transit_lift_m: float = 0.06        # extra height of an overhead approach above carry height
    max_empty_bolt_grasps: int = 2               # re-picks of a bolt for a hole after closing on nothing
    # A bolt standing on its head into the tray, still standing (policy/controller/standing_tray.py).
    standing_fingertip_margin_m: float = 0.004   # fingertips this far above the bolt's lowest point
    standing_release_gap_m: float = 0.003        # head this far above the tray floor at release
    standing_cart_speed_mps: float = 0.10        # straight moves while holding it upright
    # A lying bolt turned head-down in the hand and stood in the tray (standing_tray.py, `upend_in_tray`).
    upend_min_grip_height_m: float = 0.050       # gripper centre plane above the head's outer face, at least:
                                                 # lower and the horizontal wrist's camera mount meets the table
    upend_max_grip_height_m: float = 0.070
    upend_tip_margin_m: float = 0.002            # pads end this far short of the tip on a bolt long enough
    upend_hover_m: float = 0.25                  # head above its release height while the bolt is turned
    upend_slow_descent_m: float = 0.03           # the last stretch down goes at the standing speed
    upend_retreat_back_m: float = 0.08           # open fingers back off this far before rising
    upend_retreat_rise_m: float = 0.15           # then rise this far, clear of the bolt's tip
    upend_wall_margin_m: float = 0.012           # head corners to the tray's end walls
    upend_heading_step_rad: float = 0.21         # gripper headings tried about square to the tray's outer wall
    upend_heading_samples: int = 2
    upend_pick_pitches_rad: tuple[float, ...] = (0.22, 0.11)   # pick pitch, fingertips towards the head
    upend_pick_margin_m: float = 0.002           # pads' lower corner above the fingertip-clear height at the pick
    upend_leans_rad: tuple[float, ...] = (0.0, 0.04, 0.15, 0.30)  # bolt's lean at release; 0.04 keeps full Q


DEFAULT_PARAMS = ControllerParams()


def load_params(path: str | Path | None) -> ControllerParams:
    """Defaults, overridden by the keys of the JSON object at `path` (if it exists)."""
    if path is None or not Path(path).is_file():
        return DEFAULT_PARAMS
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    known = {f.name: f.type for f in fields(ControllerParams)}
    updates = {k: (int(v) if known[k] in ("int", int) else float(v)) for k, v in data.items() if k in known}
    return replace(DEFAULT_PARAMS, **updates)


def dump_params(params: ControllerParams) -> str:
    return json.dumps(asdict(params), indent=2, sort_keys=True)
