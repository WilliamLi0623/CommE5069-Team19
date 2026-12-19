"""Online, partially-observable feedback program for `llf-gridworld-v0`.

Zero privileged access: parses room name and door directions strictly from `obs["observation"]`
text. Never reads `env.current_scene`, `bfs_path`, `goal_room`, or simulator internals.

Maintains an episodic discovered room-door graph, visited set, and dead-end tracker, emitting
four nested levels matching our Meta-World framework:
  - `gen0_facts`: current room, available doors, visited count, revisit indicator.
  - `gen1_facts`: adds discovered frontier summary (unvisited rooms reachable via doors,
                  dead-end exclusions, explicit loop alert; NO direct move command).
  - `direction`:  names the target frontier room and next room to enter.
  - `action`:     states the explicit cardinal move (`North`/`East`/`West`/`South`).
"""
from __future__ import annotations

import collections
import re
from typing import Optional

DOOR_RE = re.compile(r"door to the (north|south|east|west) of you that takes you to the ([a-z0-9 _-]+?) room\.", re.I)
ROOM_RE = re.compile(r"You are in ([a-z0-9 _-]+?) room\.", re.I)
OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}
ACT_MAP = {"north": 0, "east": 1, "west": 2, "south": 3}
DIR_TIE_ORDER = ("north", "east", "south", "west")  # deterministic tie-break


def parse_obs(obs_text: str) -> tuple[Optional[str], dict[str, str]]:
    """Parse (room_name, {direction: neighbor_room}) strictly from observation text."""
    m = ROOM_RE.search(obs_text)
    room = m.group(1).lower() if m else None
    doors = {d.lower(): n.lower() for d, n in DOOR_RE.findall(obs_text)}
    return room, doors


class GridworldFeedback:
    """Strictly online episodic graph tracker & multi-level feedback generator."""

    def __init__(self, tie_order: tuple[str, ...] = DIR_TIE_ORDER):
        self.tie_order = tie_order
        self.reset()

    def reset(self) -> None:
        self.graph: dict[str, dict[str, str]] = {}
        self.visited: set[str] = set()
        self.visit_counts: collections.Counter[str] = collections.Counter()
        self.dead_ends: set[str] = set()
        self.history: list[str] = []

    def update(self, obs_text: str) -> tuple[Optional[str], dict[str, str]]:
        room, doors = parse_obs(obs_text)
        if room is None:
            return None, {}
        self.visited.add(room)
        self.visit_counts[room] += 1
        self.history.append(room)
        self.graph.setdefault(room, {})
        for d, nb in doors.items():
            self.graph[room][d] = nb
            self.graph.setdefault(nb, {})
            self.graph[nb].setdefault(OPPOSITE[d], room)
        # Mark dead-ends iteratively (visited room whose neighbors are all visited/dead-end, except root expansion)
        changed = True
        while changed:
            changed = False
            for r in list(self.visited):
                if r in self.dead_ends or r == room:
                    continue
                nbs = set(self.graph.get(r, {}).values())
                if nbs and all(nb in self.visited or nb in self.dead_ends for nb in nbs):
                    # Check if any neighbor is still NOT a dead-end (it's a leaf/branch)
                    active_nbs = [nb for nb in nbs if nb not in self.dead_ends]
                    if len(active_nbs) <= 1:
                        self.dead_ends.add(r)
                        changed = True
        return room, doors

    def _plan_to_frontier(self, cur_room: str) -> tuple[Optional[str], Optional[str], Optional[str], int]:
        """BFS over the DISCOVERED graph only to find the nearest unvisited room.
        Returns (next_dir, next_room, target_frontier_room, dist_steps).
        """
        if cur_room is None:
            return None, None, None, -1
        q = collections.deque([(cur_room, None, None, 0)])
        seen = {cur_room}
        while q:
            r, first_dir, first_room, dist = q.popleft()
            edges = self.graph.get(r, {})
            for d in self.tie_order:
                if d not in edges:
                    continue
                nb = edges[d]
                if nb in seen:
                    continue
                seen.add(nb)
                fd = first_dir if first_dir is not None else d
                fr = first_room if first_room is not None else nb
                if nb not in self.visited:
                    return fd, fr, nb, dist + 1
                q.append((nb, fd, fr, dist + 1))
        return None, None, None, -1

    def unvisited_adjacent(self, cur_room: str) -> list[tuple[str, str]]:
        edges = self.graph.get(cur_room, {})
        return [(d, edges[d]) for d in self.tie_order if d in edges and edges[d] not in self.visited]

    def make_feedback(self, obs_text: str, level: str = "action", steps_left: int = 20) -> tuple[str, Optional[str]]:
        """Update online state from obs_text and return (feedback_text, suggested_dir)."""
        room, doors = self.update(obs_text)
        if room is None:
            return "Observation unparsed.", None
        next_dir, next_room, target_room, dist = self._plan_to_frontier(room)
        n_vis = len(self.visited)
        v_cnt = self.visit_counts[room]
        door_list = ", ".join(f"{d}->{doors[d]}" for d in self.tie_order if d in doors) or "none"

        if level == "none":
            return "", next_dir
        if level == "gen0_facts":
            revis = "You have visited this room before." if v_cnt > 1 else "First visit to this room."
            fb = f"Current room: {room}. Doors: {door_list}. Visited rooms: {n_vis}. {revis} Steps left: {steps_left}."
            return fb, next_dir

        # gen1_facts, direction, action
        unvis_adj = self.unvisited_adjacent(room)
        dead_adj = [nb for d, nb in doors.items() if nb in self.dead_ends]
        parts = [f"Current room: {room} (visits: {v_cnt}). Doors: {door_list}."]
        if unvis_adj:
            parts.append("Unvisited adjacent rooms: " + ", ".join(f"{nb} ({d})" for d, nb in unvis_adj) + ".")
        else:
            parts.append("All adjacent rooms have already been visited.")
        if dead_adj:
            parts.append("Explored dead-end branches: " + ", ".join(sorted(set(dead_adj))) + ".")
        if v_cnt >= 2:
            parts.append("Loop warning: avoid revisiting explored dead-end rooms.")
        parts.append(f"Total unique rooms visited: {n_vis}. Steps left: {steps_left}.")

        if level == "gen1_facts":
            if target_room is not None and dist > 1:
                parts.append(f"Nearest unexplored frontier room in your map: {target_room} ({dist} steps away).")
            return " ".join(parts), next_dir

        if level in ("direction", "action"):
            if next_room is not None and target_room is not None:
                parts.append(f"Next target room: {next_room} (toward unexplored frontier {target_room}).")
            if level == "action" and next_dir is not None:
                parts.append(f"Suggested next action: {next_dir.capitalize()} (action {ACT_MAP[next_dir]}).")
            return " ".join(parts), next_dir

        raise ValueError(f"Unknown level: {level}")
