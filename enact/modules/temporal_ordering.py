#!/usr/bin/env python3
"""
Temporal Ordering: Assign timestamps to action sequences
Baseline: Equal time spacing
Future: Learned temporal model from TRUMANS data
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class TimedAction:
    """Action with temporal information"""
    action_id: int
    verb: str
    body_part: str
    target_object: str
    start_time: float  # seconds
    end_time: float  # seconds
    duration: float  # seconds

    def __repr__(self):
        return f"[{self.start_time:.1f}s - {self.end_time:.1f}s] {self.verb} ({self.body_part} -> {self.target_object})"


class TemporalOrderer:
    """Assign timestamps to action sequences"""

    # Default action durations (seconds) - can be learned from data
    DEFAULT_DURATIONS = {
        "walk": 2.0,
        "sit": 1.5,
        "stand": 1.0,
        "grab": 0.8,
        "place": 0.8,
        "lean": 1.2,
        "turn": 0.5,
        "reach": 1.0,
        "pull": 1.0,
        "push": 1.0,
    }

    def __init__(self, mode="equal", default_duration=1.5):
        """
        Initialize temporal orderer

        Args:
            mode: "equal" (equal spacing) or "heuristic" (use default durations)
            default_duration: Default action duration in seconds
        """
        self.mode = mode
        self.default_duration = default_duration

    def assign_timestamps(
        self,
        actions: List,  # List of Action objects
        total_duration: Optional[float] = None
    ) -> List[TimedAction]:
        """
        Assign timestamps to actions

        Args:
            actions: List of Action objects (from VLM parser)
            total_duration: Total sequence duration (for equal spacing mode)

        Returns:
            List of TimedAction objects with start/end times
        """
        if self.mode == "equal":
            return self._equal_spacing(actions, total_duration)
        elif self.mode == "heuristic":
            return self._heuristic_durations(actions)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _equal_spacing(
        self,
        actions: List,
        total_duration: Optional[float] = None
    ) -> List[TimedAction]:
        """Equal time spacing for all actions"""
        n_actions = len(actions)

        if total_duration is None:
            # Default: 1.5 seconds per action
            total_duration = n_actions * self.default_duration

        # Equal duration per action
        action_duration = total_duration / n_actions

        timed_actions = []
        for i, action in enumerate(actions):
            start_time = i * action_duration
            end_time = (i + 1) * action_duration

            timed_action = TimedAction(
                action_id=i,
                verb=action.verb,
                body_part=action.body_part,
                target_object=action.target_object,
                start_time=start_time,
                end_time=end_time,
                duration=action_duration
            )
            timed_actions.append(timed_action)

        return timed_actions

    def _heuristic_durations(self, actions: List) -> List[TimedAction]:
        """Use heuristic durations based on action type"""
        timed_actions = []
        current_time = 0.0

        for i, action in enumerate(actions):
            # Get duration from lookup table or use default
            duration = self.DEFAULT_DURATIONS.get(
                action.verb.lower(),
                self.default_duration
            )

            timed_action = TimedAction(
                action_id=i,
                verb=action.verb,
                body_part=action.body_part,
                target_object=action.target_object,
                start_time=current_time,
                end_time=current_time + duration,
                duration=duration
            )
            timed_actions.append(timed_action)

            current_time += duration

        return timed_actions

    def export_timeline(
        self,
        timed_actions: List[TimedAction],
        output_path: str
    ):
        """Export timeline to JSON file"""
        import json
        from pathlib import Path

        timeline = []
        for ta in timed_actions:
            timeline.append({
                "action_id": ta.action_id,
                "verb": ta.verb,
                "body_part": ta.body_part,
                "target_object": ta.target_object,
                "start_time": round(ta.start_time, 2),
                "end_time": round(ta.end_time, 2),
                "duration": round(ta.duration, 2)
            })

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(timeline, f, indent=2)

        print(f"✓ Saved timeline: {output_path}")

    def visualize_timeline(self, timed_actions: List[TimedAction]):
        """Print ASCII timeline visualization"""
        print(f"\n{'='*60}")
        print(f"Action Timeline")
        print(f"{'='*60}\n")

        total_time = timed_actions[-1].end_time if timed_actions else 0
        print(f"Total duration: {total_time:.1f}s")
        print()

        # Timeline bars
        bar_width = 50
        for ta in timed_actions:
            # Normalize to bar width
            start_pos = int((ta.start_time / total_time) * bar_width)
            end_pos = int((ta.end_time / total_time) * bar_width)
            bar_len = max(1, end_pos - start_pos)

            # Create bar
            bar = ' ' * start_pos + '█' * bar_len

            print(f"[{ta.start_time:4.1f}s - {ta.end_time:4.1f}s] {bar:<{bar_width}} | {ta.verb} ({ta.target_object})")

        print(f"\n{'='*60}\n")


def main():
    """Test the temporal orderer"""
    import argparse
    import sys
    from pathlib import Path

    # Add modules path
    sys.path.insert(0, str(Path(__file__).parent))
    from vlm_action_parser import Action

    parser = argparse.ArgumentParser(description='Temporal Orderer')
    parser.add_argument('--mode', choices=['equal', 'heuristic'], default='equal',
                        help='Timing mode')
    parser.add_argument('--duration', type=float, help='Total duration (for equal mode)')
    parser.add_argument('-o', '--output', help='Output JSON file')

    args = parser.parse_args()

    # Test with example actions
    actions = [
        Action(verb="walk", body_part="feet", target_object="chair"),
        Action(verb="sit", body_part="pelvis", target_object="chair"),
        Action(verb="reach", body_part="hand", target_object="table"),
        Action(verb="grab", body_part="hand", target_object="cup"),
    ]

    print(f"\n{'='*60}")
    print(f"Temporal Orderer ({args.mode} mode)")
    print(f"{'='*60}\n")

    print(f"Input actions:")
    for i, a in enumerate(actions, 1):
        print(f"  {i}. {a}")
    print()

    # Assign timestamps
    orderer = TemporalOrderer(mode=args.mode)
    timed_actions = orderer.assign_timestamps(actions, args.duration)

    # Visualize
    orderer.visualize_timeline(timed_actions)

    # Export
    if args.output:
        orderer.export_timeline(timed_actions, args.output)


if __name__ == "__main__":
    main()
