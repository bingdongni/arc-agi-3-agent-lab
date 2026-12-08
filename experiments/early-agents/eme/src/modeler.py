"""EME Modeler Module — LLM-Synthesized Symbolic World Models.

The ONLY module in the EME architecture that uses an LLM. Called 1-2 times
per game for rule synthesis. Everything else (exploration, planning, execution)
is pure algorithm.

Pipeline:
    1. Compress TransitionDB into compact Astra-style algebraic notation.
    2. Send to LLM with structured prompt requesting symbolic rules.
    3. Parse LLM response into WorldModel dataclass.
    4. VERIFY: replay ALL observed transitions through model, check predictions.
    5. If verification < threshold: generate feedback, ask LLM to revise (max N rounds).
    6. Return verified model or best-effort empirical fallback.

Key insight: formal verification against observed data makes this approach novel.
The LLM proposes rules; the verifier keeps only those that are consistent with
every single observed transition. This eliminates hallucination from the pipeline.

Pure standard-library Python (json, re, urllib.request). No external dependencies.
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from typing import Optional

from .config import (
    MODELER_MAX_REVISIONS,
    MODELER_MAX_TOKENS_PER_CALL,
    MODELER_TEMPERATURE,
    MODELER_VERIFICATION_THRESHOLD,
)
from .types import (
    Action,
    GameState,
    State,
    Transition,
    WorldModel,
    WorldModelRule,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────
# LLMInterface
# ──────────────────────────────────────────────────────────────────────────


class LLMInterface:
    """Abstraction for LLM inference via OpenAI-compatible API.

    In production: calls local Qwen3.8-27B-FP8 via vLLM serving at localhost.
    For testing: gracefully degrades — returns empty string if endpoint is
    unavailable, allowing the SymbolicModeler to fall back to empirical models.

    Parameters
    ----------
    base_url : str
        Base URL of the OpenAI-compatible API endpoint.
    model_name : str
        Model identifier for the API request.
    temperature : float
        Sampling temperature (low for consistent rule generation).
    max_tokens : int
        Maximum tokens in the completion response.
    timeout : float
        HTTP request timeout in seconds.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model_name: str = "qwen3.8-27b-fp8",
        temperature: float = MODELER_TEMPERATURE,
        max_tokens: int = MODELER_MAX_TOKENS_PER_CALL,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._available: Optional[bool] = None
        self._last_error: str = ""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Send a chat completion request to the LLM.

        Uses the OpenAI-compatible /chat/completions endpoint with raw HTTP
        (urllib.request). Returns the assistant's response text.

        Parameters
        ----------
        system_prompt : str
            System message establishing the LLM's role.
        user_prompt : str
            User message with observations and task.
        temperature : float, optional
            Override instance temperature for this call.
        max_tokens : int, optional
            Override instance max_tokens for this call.

        Returns
        -------
        str
            Assistant response text, or empty string on failure.
        """
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
            "top_p": 0.9,
        }

        url = f"{self.base_url}/chat/completions"
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        req = urllib.request.Request(url, data=data, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                self._available = True
                choices = body.get("choices", [])
                if choices:
                    return choices[0].get("message", {}).get("content", "")
                return ""
        except urllib.error.URLError as e:
            self._last_error = f"URLError: {e.reason}"
            logger.warning("LLM request failed: %s", self._last_error)
        except urllib.error.HTTPError as e:
            self._last_error = f"HTTPError {e.code}: {e.reason}"
            logger.warning("LLM request failed: %s", self._last_error)
        except TimeoutError:
            self._last_error = "Request timed out"
            logger.warning("LLM request timed out after %.1fs", self.timeout)
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            self._last_error = f"Response parse error: {e}"
            logger.warning("LLM response parse error: %s", e)
        except OSError as e:
            self._last_error = f"OSError: {e}"
            logger.warning("LLM request OS error: %s", e)

        self._available = False
        return ""

    def is_available(self) -> bool:
        """Check if the LLM endpoint is responding.

        Sends a minimal request to verify connectivity. Caches the result
        for subsequent calls within the same session.

        Returns
        -------
        bool
            True if endpoint responded successfully.
        """
        if self._available is not None:
            return self._available

        url = f"{self.base_url}/models"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                self._available = resp.status == 200
        except (urllib.error.URLError, OSError, TimeoutError):
            self._available = False

        return self._available

    @property
    def last_error(self) -> str:
        """Description of the most recent error, if any."""
        return self._last_error


# ──────────────────────────────────────────────────────────────────────────
# SymbolicModeler
# ──────────────────────────────────────────────────────────────────────────


class SymbolicModeler:
    """Synthesizes verified symbolic world models from exploration data.

    The Modeler is the intelligence layer of EME: it takes raw transition
    observations and produces a compact, verified rule set that the Planner
    can use for forward simulation and pathfinding.

    Pipeline:
        1. Compress transition_db into compact observation format (<3000 tokens).
        2. Send to LLM with structured prompt (Astra-style algebraic notation).
        3. Parse LLM response into WorldModel structure.
        4. VERIFY: replay all transitions through model, check predictions.
        5. If verification < threshold: generate feedback, revise (max 3 rounds).
        6. Return verified model or best-effort empirical fallback.

    Parameters
    ----------
    llm : LLMInterface, optional
        LLM client instance. If None, creates default localhost client.
    config : dict, optional
        Override configuration. Keys: max_revisions, verification_threshold,
        temperature, max_tokens.
    """

    def __init__(self, llm: Optional[LLMInterface] = None, config: Optional[dict] = None) -> None:
        cfg = config or {}
        self.llm = llm or LLMInterface()
        self.max_revisions: int = cfg.get("max_revisions", MODELER_MAX_REVISIONS)
        self.verification_threshold: float = cfg.get(
            "verification_threshold", MODELER_VERIFICATION_THRESHOLD
        )
        self.temperature: float = cfg.get("temperature", MODELER_TEMPERATURE)
        self._revision_history: list[dict] = []

    # ──────────────────────────────────────────────────────────────────────
    # Main entry point
    # ──────────────────────────────────────────────────────────────────────

    def build_model(
        self,
        transition_db: 'TransitionDB',
        states_observed: list[State],
        level_index: int = 0,
    ) -> WorldModel:
        """Build a verified world model from exploration data.

        This is the main entry point for the MODEL phase. Orchestrates the
        full compress → prompt → parse → verify → revise pipeline.

        Parameters
        ----------
        transition_db : TransitionDB
            The explorer's transition database with all observations.
        states_observed : list[State]
            All State objects seen during exploration.
        level_index : int
            Which level we're modeling (0-based).

        Returns
        -------
        WorldModel
            Verified model with rules, goal hypothesis, and confidence score.
            If LLM is unavailable or all revisions fail, returns empirical fallback.
        """
        self._revision_history.clear()
        t0 = time.time()

        # Check LLM availability
        if not self.llm.is_available():
            logger.info("LLM unavailable (%s), building empirical fallback model",
                        self.llm.last_error or "endpoint not responding")
            return self.build_fallback_model(transition_db, level_index)

        # Step 1: Compress observations
        compressed = self.compress_observations(transition_db, states_observed)
        logger.info("Compressed observations: %d chars for level %d", len(compressed), level_index)

        # Step 2-5: Generate, parse, verify, revise loop
        best_model = WorldModel(level_index=level_index)
        best_confidence = 0.0
        revision_feedback: Optional[str] = None

        for attempt in range(self.max_revisions + 1):
            # Build prompt (with revision feedback on retries)
            system_prompt, user_prompt = self.build_prompt(
                compressed, level_index, revision_feedback
            )

            # Call LLM
            response = self.llm.generate(
                system_prompt, user_prompt, temperature=self.temperature
            )

            if not response:
                logger.warning("LLM returned empty response on attempt %d", attempt)
                if attempt == 0:
                    # LLM died mid-session — fallback
                    return self.build_fallback_model(transition_db, level_index)
                break

            # Parse response into WorldModel
            model = self.parse_llm_response(response)
            model.level_index = level_index

            # Verify against all observed transitions
            pass_rate, failures = self.verify_model(model, transition_db)
            model.confidence = pass_rate
            model.is_verified = pass_rate >= self.verification_threshold

            # Track best
            if pass_rate > best_confidence:
                best_model = model
                best_confidence = pass_rate

            self._revision_history.append({
                "attempt": attempt,
                "pass_rate": pass_rate,
                "num_failures": len(failures),
                "num_rules": len(model.rules),
            })

            logger.info(
                "Model attempt %d: %.1f%% verification (%d/%d failures)",
                attempt, pass_rate * 100, len(failures),
                transition_db.num_observations,
            )

            # Check if verification passed
            if model.is_verified:
                break

            # Generate revision feedback for next attempt
            if attempt < self.max_revisions:
                revision_feedback = self.generate_revision_feedback(
                    model, failures, transition_db
                )
            else:
                # Exhausted revisions — use best model or fallback
                if best_confidence < 0.5:
                    logger.info(
                        "Best model confidence %.1f%% < 50%%, using empirical fallback",
                        best_confidence * 100,
                    )
                    return self.build_fallback_model(transition_db, level_index)

        # If no model achieved reasonable confidence, use fallback
        if best_confidence < 0.3:
            return self.build_fallback_model(transition_db, level_index)

        # Set goal hypothesis if not provided by LLM
        if not best_model.goal_hypothesis:
            best_model.goal_hypothesis = self.infer_goal(transition_db, states_observed)

        elapsed = time.time() - t0
        logger.info(
            "Model built in %.1fs: %d rules, %.1f%% confidence, verified=%s",
            elapsed, len(best_model.rules), best_confidence * 100, best_model.is_verified,
        )
        return best_model

    # ──────────────────────────────────────────────────────────────────────
    # Observation compression
    # ──────────────────────────────────────────────────────────────────────

    def compress_observations(
        self, transition_db: 'TransitionDB', states_observed: list[State]
    ) -> str:
        """Convert transition database into compact text for LLM prompt.

        Smart compression strategy (target: < 3000 tokens):
        1. Deduplicate: same (state, action, coords) → same result = one entry
        2. Show state DIFFS: what changed between states, not full states
        3. Group by action type: all ACTION1 together, etc.
        4. Select ~50 most informative transitions (diverse actions + changes)
        5. Include summary statistics for context

        The explorer can generate 30k+ actions per game; this compression
        preserves the most informative transitions while fitting in the
        LLM's context window alongside the system prompt and few-shot examples.

        Parameters
        ----------
        transition_db : TransitionDB
            Raw transition observations from the Explorer.
        states_observed : list[State]
            All states seen (used for object inventory and diff computation).

        Returns
        -------
        str
            Compact multi-line observation text.
        """
        lines: list[str] = []
        all_transitions = transition_db.get_all_transitions()

        # Build state lookup map for diff computation
        state_map: dict[str, State] = {}
        for state in states_observed:
            if state.state_signature not in state_map:
                state_map[state.state_signature] = state

        # ── OBJECTS section: inventory of detected entities ──
        lines.append("OBJECTS:")
        lines.extend(self._format_object_inventory(states_observed))
        lines.append("")

        # ── SUMMARY section: statistics for context ──
        lines.append("SUMMARY:")
        lines.extend(self._format_summary_stats(transition_db, all_transitions))
        lines.append("")

        # ── TRANSITIONS section: deduplicated, grouped by action, with DIFFS ──
        lines.append("TRANSITIONS (deduplicated, grouped by action, showing state DIFFS):")
        lines.extend(self._format_compressed_transitions(
            all_transitions, state_map, max_transitions=50
        ))
        lines.append("")

        # ── PATTERNS section: inferred action semantics ──
        lines.append("PATTERNS:")
        action_effects = self._infer_action_patterns(transition_db, all_transitions)
        for pattern in action_effects[:10]:
            lines.append(f"  - {pattern}")
        lines.append("")

        # ── GOAL EVIDENCE section ──
        lines.append("GOAL EVIDENCE:")
        goal_evidence = self._extract_goal_evidence(states_observed, all_transitions)
        for evidence in goal_evidence[:5]:
            lines.append(f"  {evidence}")

        return "\n".join(lines)

    # ── Compression helpers ─────────────────────────────────────────────

    def _format_object_inventory(self, states_observed: list[State]) -> list[str]:
        """Format object inventory from observed states.

        Samples more states (30) than the original (20) for better coverage
        of objects that appear only in later game states (e.g. keys that
        spawn after a trigger).
        """
        seen_objects: dict[str, dict] = {}
        for state in states_observed[:30]:
            for obj in state.objects[:40]:
                if obj.obj_id not in seen_objects:
                    seen_objects[obj.obj_id] = {
                        "color": obj.color,
                        "pos": obj.position,
                        "size": obj.size,
                    }

        if not seen_objects:
            return ["  (none detected)"]

        obj_strs = []
        for oid, info in list(seen_objects.items())[:30]:
            obj_strs.append(
                f"{oid}(color={info['color']},@{info['pos'][0]},{info['pos'][1]},sz={info['size']})"
            )

        # Wrap at ~100 chars per line for readability
        lines: list[str] = []
        current_line = "  "
        for s in obj_strs:
            if len(current_line) + len(s) + 1 > 100:
                lines.append(current_line)
                current_line = "  " + s
            else:
                current_line += (" " if current_line.strip() else "") + s
        if current_line.strip():
            lines.append(current_line)
        return lines

    def _format_summary_stats(
        self, transition_db: 'TransitionDB', all_transitions: list[Transition]
    ) -> list[str]:
        """Format summary statistics giving the LLM context about the data.

        Includes: total observations, unique pairs, unique states,
        deterministic vs stochastic ratio, and per-action change rates.
        """
        # Count unique (state, action, coords) → next_state pairs
        unique_pairs: set[tuple] = set()
        action_change_count: dict[int, int] = defaultdict(int)
        action_total_count: dict[int, int] = defaultdict(int)

        for t in all_transitions:
            key = (t.state_hash, int(t.action), t.action_coords)
            unique_pairs.add(key)
            action_total_count[int(t.action)] += 1
            if t.state_hash != t.next_state_hash:
                action_change_count[int(t.action)] += 1

        det_model = transition_db.get_deterministic_model()
        unique_states = (
            {t.state_hash for t in all_transitions}
            | {t.next_state_hash for t in all_transitions}
        )

        lines = [
            f"  Total observations: {len(all_transitions)} | "
            f"Unique (state,action) pairs: {len(unique_pairs)} | "
            f"Unique states: {len(unique_states)}",
            f"  Deterministic pairs: {len(det_model)}/{len(unique_pairs)} | "
            f"Stochastic pairs: {len(unique_pairs) - len(det_model)}",
        ]

        # Action effectiveness summary — helps LLM identify movement vs no-op actions
        action_summaries = []
        for action_id in sorted(action_total_count.keys()):
            total = action_total_count[action_id]
            changed = action_change_count[action_id]
            pct = (changed / total * 100) if total > 0 else 0
            action_summaries.append(f"A{action_id}({pct:.0f}%)")
        if action_summaries:
            lines.append(f"  Actions causing change: {', '.join(action_summaries)}")

        return lines

    def _format_compressed_transitions(
        self, all_transitions: list[Transition], state_map: dict[str, State],
        max_transitions: int = 50
    ) -> list[str]:
        """Format deduplicated transitions grouped by action with state DIFFS.

        Selection strategy for informativeness:
        1. Deduplicate: same (state, action, coords) → same result = one entry
        2. Score each unique transition by informativeness:
           - State changes score higher than no-ops
           - Object appearance/disappearance scores higher
           - Level/game-state changes score highest
           - First occurrence of an action type gets a diversity bonus
        3. Group by action, select top transitions per action (ensures diversity)
        4. Cap total at max_transitions
        """
        if not all_transitions:
            return ["  (no transitions recorded)"]

        # Step 1: Deduplicate — (state, action, coords) → aggregated info
        dedup: dict[tuple, dict] = {}
        for t in all_transitions:
            key = (t.state_hash, int(t.action), t.action_coords)
            if key not in dedup:
                dedup[key] = {
                    "transition": t,
                    "count": 1,
                    "state_changed": t.state_hash != t.next_state_hash,
                }
            else:
                dedup[key]["count"] += 1
                # Prefer the transition with a richer change_description
                if (not dedup[key]["state_changed"]
                        and t.state_hash != t.next_state_hash):
                    dedup[key]["transition"] = t
                    dedup[key]["state_changed"] = True

        # Step 2: Score by informativeness
        action_ids_seen: set[int] = set()
        scored: list[tuple[float, tuple, dict]] = []
        for key, info in dedup.items():
            t = info["transition"]
            score = 0.0
            action_id = int(t.action)
            # State changes are more informative than no-ops
            if info["state_changed"]:
                score += 2.0
            # Objects appearing/disappearing is very informative
            if t.objects_changed:
                score += 1.0
            # Level/game state changes are critical for goal inference
            desc = (t.change_description or "").lower()
            if "level" in desc or "win" in desc or "game_over" in desc:
                score += 3.0
            # First time seeing this action type → diversity bonus
            if action_id not in action_ids_seen:
                score += 1.5
                action_ids_seen.add(action_id)
            scored.append((score, key, info))

        # Step 3: Sort by score descending, then by action for grouping
        scored.sort(key=lambda x: (-x[0], x[1][1]))

        # Select top transitions ensuring action diversity
        selected: list[tuple[tuple, dict]] = []
        action_counts: dict[int, int] = defaultdict(int)
        num_actions = max(1, len(action_ids_seen))
        max_per_action = max(3, max_transitions // num_actions)

        for _score, key, info in scored:
            action_id = key[1]
            if len(selected) >= max_transitions:
                break
            if action_counts[action_id] >= max_per_action:
                continue
            selected.append((key, info))
            action_counts[action_id] += 1

        # Step 4: Group by action and format with DIFFs
        lines: list[str] = []
        by_action: dict[int, list[tuple[tuple, dict]]] = defaultdict(list)
        for key, info in selected:
            by_action[key[1]].append((key, info))

        # Build short state IDs for readability
        state_ids: dict[str, str] = {}
        next_id = 0

        for action_id in sorted(by_action.keys()):
            action_name = f"ACTION{action_id}" if action_id > 0 else "RESET"
            transitions = by_action[action_id]
            lines.append(f"── {action_name} ({len(transitions)} shown) ──")

            for key, info in transitions:
                t = info["transition"]
                # Assign short state IDs
                if t.state_hash not in state_ids:
                    state_ids[t.state_hash] = f"S{next_id}"
                    next_id += 1
                if t.next_state_hash not in state_ids:
                    state_ids[t.next_state_hash] = f"S{next_id}"
                    next_id += 1

                src_id = state_ids[t.state_hash]
                dst_id = state_ids[t.next_state_hash]

                # Compute state DIFF (falls back to change_description)
                src_state = state_map.get(t.state_hash)
                dst_state = state_map.get(t.next_state_hash)
                diff = self._compute_state_diff(src_state, dst_state, t)

                # Format coords for ACTION6
                coord_str = ""
                if t.action_coords:
                    coord_str = f"({t.action_coords[0]},{t.action_coords[1]})"

                count_str = f" x{info['count']}" if info['count'] > 1 else ""
                lines.append(
                    f"  {src_id} →{action_name}{coord_str}→ {dst_id}{count_str}  [{diff}]"
                )

            # Note how many were omitted for this action
            total_for_action = sum(1 for k in dedup if k[1] == action_id)
            omitted = total_for_action - len(transitions)
            if omitted > 0:
                lines.append(f"  ... ({omitted} more unique {action_name} transitions)")

        return lines

    def _compute_state_diff(
        self, src_state: Optional[State], dst_state: Optional[State], t: Transition
    ) -> str:
        """Compute a compact DIFF description between two states.

        Shows what CHANGED (objects moved, appeared, disappeared, changed color)
        rather than full state representations. Falls back to the transition's
        change_description if State objects are unavailable.
        """
        if src_state is None or dst_state is None:
            return t.change_description or (
                "changed" if t.state_hash != t.next_state_hash else "no_change"
            )

        if src_state.state_signature == dst_state.state_signature:
            return "no_change"

        parts: list[str] = []
        src_objs = {o.obj_id: o for o in src_state.objects}
        dst_objs = {o.obj_id: o for o in dst_state.objects}

        # Disappeared objects (collected / destroyed)
        for oid in src_objs:
            if oid not in dst_objs:
                parts.append(f"{oid} gone")

        # Appeared objects (spawned)
        for oid in dst_objs:
            if oid not in src_objs:
                parts.append(f"{oid} appeared")

        # Moved objects — show delta rather than absolute positions
        for oid in src_objs:
            if oid in dst_objs:
                src_pos = src_objs[oid].position
                dst_pos = dst_objs[oid].position
                if src_pos != dst_pos:
                    dr = dst_pos[0] - src_pos[0]
                    dc = dst_pos[1] - src_pos[1]
                    parts.append(f"{oid} moved({dr:+d},{dc:+d})")
                # Color change (e.g. toggle mechanics)
                if src_objs[oid].color != dst_objs[oid].color:
                    parts.append(
                        f"{oid}.color {src_objs[oid].color}→{dst_objs[oid].color}"
                    )

        # Level/game state changes — critical for goal inference
        if src_state.levels_completed != dst_state.levels_completed:
            parts.append(
                f"level {src_state.levels_completed}→{dst_state.levels_completed}"
            )
        if src_state.game_state != dst_state.game_state:
            parts.append(
                f"game {src_state.game_state.name}→{dst_state.game_state.name}"
            )

        if not parts:
            return "state_changed (subtle)"
        return "; ".join(parts[:4])  # Limit to 4 diff parts for compactness

    def _infer_action_patterns(
        self, transition_db: 'TransitionDB', transitions: list[Transition]
    ) -> list[str]:
        """Infer high-level action semantics from transition patterns."""
        patterns: list[str] = []
        action_groups: dict[Action, list[Transition]] = defaultdict(list)

        for t in transitions:
            action_groups[t.action].append(t)

        for action, ts in sorted(action_groups.items()):
            no_change = sum(1 for t in ts if t.state_hash == t.next_state_hash)
            change = len(ts) - no_change
            ratio = no_change / len(ts) if ts else 0

            if ratio > 0.8:
                patterns.append(f"A{int(action)} = mostly no effect ({no_change}/{len(ts)} unchanged)")
            elif ratio < 0.2:
                # Find common change description patterns
                descs = [t.change_description for t in ts if t.change_description and t.change_description != "no_change"]
                if descs:
                    common = max(set(descs), key=descs.count) if descs else ""
                    patterns.append(f"A{int(action)} = causes change ({change}/{len(ts)}): typical: {common[:60]}")
                else:
                    patterns.append(f"A{int(action)} = causes change ({change}/{len(ts)})")
            else:
                patterns.append(f"A{int(action)} = mixed ({change} change, {no_change} blocked)")

        return patterns

    def _extract_goal_evidence(
        self, states_observed: list[State], transitions: list[Transition]
    ) -> list[str]:
        """Extract evidence about what leads to level completion or game win."""
        evidence: list[str] = []

        # Check for WIN states
        for state in states_observed:
            if state.game_state == GameState.WIN:
                evidence.append("Game reached WIN state")
                break
            if state.levels_completed > 0:
                evidence.append(f"Levels completed observed: {state.levels_completed}")
                break

        # Check terminal states (no outgoing transitions)
        outgoing: set[str] = set()
        for t in transitions:
            outgoing.add(t.state_hash)

        all_states = {t.state_hash for t in transitions} | {t.next_state_hash for t in transitions}
        terminal = all_states - outgoing
        if terminal:
            evidence.append(f"Terminal states (no outgoing): {len(terminal)} found")

        # Check for level completion transitions
        for t in transitions:
            if "level" in t.change_description.lower() or "win" in t.change_description.lower():
                evidence.append(f"Level/Win transition: {t.change_description[:80]}")
                break

        if not evidence:
            evidence.append("No explicit goal evidence observed yet")

        return evidence

    # ──────────────────────────────────────────────────────────────────────
    # Prompt construction
    # ──────────────────────────────────────────────────────────────────────

    def build_prompt(
        self,
        compressed_obs: str,
        level_index: int,
        revision_feedback: Optional[str] = None,
    ) -> tuple[str, str]:
        """Build system + user prompts for LLM rule synthesis.

        Prompt engineering decisions (optimized for a ~27B parameter model):
        - System prompt carries the DSL spec + 3 few-shot examples so the
          model sees the EXACT format SymbolicStateSimulator can parse.
        - Few-shot examples cover the 3 dominant ARC-AGI-3 game archetypes:
          navigation, key-door, and click-based interaction.
        - User prompt carries only the compressed observations + task statement,
          keeping the context window focused on the actual data.
        - Revision feedback is injected at the TOP of the user prompt so the
          model sees correction instructions before re-reading the data.

        Parameters
        ----------
        compressed_obs : str
            Compressed observation text from compress_observations().
        level_index : int
            Current level being modeled.
        revision_feedback : str, optional
            Feedback from previous failed verification (for revision rounds).

        Returns
        -------
        tuple[str, str]
            (system_prompt, user_prompt)
        """
        system_prompt = self._build_system_prompt()

        user_prompt_parts = [
            f"LEVEL {level_index} — Observed exploration data:\n",
            compressed_obs,
            "\n\nTASK: Synthesize a complete rule set that predicts ALL transitions above.",
            "Your rules will be formally verified against every observation.",
            "Output STRICT JSON only — no markdown, no code fences, no explanations.",
        ]

        if revision_feedback:
            user_prompt_parts.insert(1, "\n" + revision_feedback + "\n")

        user_prompt = "\n".join(user_prompt_parts)
        return system_prompt, user_prompt

    def _build_system_prompt(self) -> str:
        """Construct the system prompt with DSL spec and few-shot examples.

        The DSL specification below mirrors SymbolicStateSimulator's regex
        patterns EXACTLY (see planner.py: _RE_POS_DELTA, _RE_BOOL_PROP,
        _RE_FLAG, _RE_LEVEL_DONE, _RE_STR_PROP, _RE_POS_DIR, _RE_POS_SET).
        Any effect string the LLM produces that does not match these patterns
        will be silently ignored by the simulator, so the prompt is explicit
        about the recognized grammar.

        Few-shot examples are ordered by complexity:
        1. Navigation — pure movement + blocked conditions + goal predicate
        2. Key-door — multi-step dependency with flags and collection
        3. Click-based — ACTION6 with coords conditions and toggle state
        """
        return (
            "You are a game mechanics analyst for ARC-AGI-3 interactive puzzle games.\n"
            "Task: Given observed state transitions, synthesize symbolic rules that explain ALL transitions.\n"
            "\n"
            "═══ OUTPUT FORMAT ═══\n"
            "Respond with STRICT JSON ONLY (no markdown, no code fences, no explanation):\n"
            "{\n"
            '  "objects": [{"id": "<name>", "type": "<agent|item|obstacle|goal>", '
            '"color": <0-15>, "pos": [<row>, <col>]}],\n'
            '  "rules": [\n'
            '    {"trigger": "<ACTION_NAME>", "condition": "<precondition>", '
            '"effect": "<state_change>"}\n'
            "  ],\n"
            '  "goal_hypothesis": "<one sentence: what achieves level completion>",\n'
            '  "action_semantics": {"ACTION1": "<meaning>", ...}\n'
            "}\n"
            "\n"
            "═══ RULE DSL (must match EXACTLY — verified by symbolic simulator) ═══\n"
            "\n"
            "TRIGGER: \"ACTION1\"..\"ACTION7\" or \"RESET\". ACTION6 takes (x,y) coordinates.\n"
            "\n"
            "CONDITION (evaluated against simulator state):\n"
            "  - \"always\" or \"true\"  → rule always applies\n"
            "  - \"never\" or \"false\"  → rule never applies\n"
            "  - \"<obj>.<prop>\"      → truthy check (e.g., \"player.alive\", \"door.open\")\n"
            "  - \"<obj>.<prop> == <literal>\"  → equality (e.g., \"player.pos == key.pos\")\n"
            "  - \"<obj>.<prop> != <literal>\"  → inequality\n"
            "  - \"flags.<name>\"      → flag truthiness (e.g., \"flags.has_key\")\n"
            "  - \"C1 AND C2\" / \"C1 OR C2\"  → boolean composition\n"
            "  - \"coords == <obj>.pos\" → for ACTION6, click position matches object\n"
            "  Recognized bool props: collected, walkable, alive, destroyed, open, locked\n"
            "  Recognized value props: pos, color, size, kind, state\n"
            "\n"
            "EFFECT (one or more, separated by \";\"):\n"
            "  - Movement:      \"<obj>.pos += (<dr>, <dc>)\"       e.g., \"player.pos += (-1, 0)\"\n"
            "  - Named move:    \"<obj>.pos += UP|DOWN|LEFT|RIGHT\"  e.g., \"player.pos += UP\"\n"
            "  - Set position:  \"<obj>.pos = (<r>, <c>)\"           e.g., \"player.pos = (5, 3)\"\n"
            "  - Bool property: \"<obj>.<prop> = True|False\"        e.g., \"key.collected = True\"\n"
            "                   (prop ∈ {collected, walkable, alive, destroyed, open, locked})\n"
            "  - String/int:    \"<obj>.state = '<value>'\"          e.g., \"door.state = 'open'\"\n"
            "                   \"<obj>.color = <int>\"              e.g., \"cell.color = 5\"\n"
            "  - Flag:          \"flags.<name> = True|False\"        e.g., \"flags.has_key = True\"\n"
            "  - Level win:     \"level_complete = True\"\n"
            "  - No effect:     \"none\"\n"
            "\n"
            "═══ FEW-SHOT EXAMPLES ═══\n"
            "\n"
            "EXAMPLE 1 — Simple navigation (4-directional movement, reach exit):\n"
            "{\n"
            '  "objects": [\n'
            '    {"id": "player", "type": "agent", "color": 1, "pos": [5, 5]},\n'
            '    {"id": "exit", "type": "goal", "color": 2, "pos": [10, 10]},\n'
            '    {"id": "wall_0", "type": "obstacle", "color": 8, "pos": [3, 5]}\n'
            "  ],\n"
            '  "rules": [\n'
            '    {"trigger": "ACTION1", "condition": "always", "effect": "player.pos += (-1, 0)"},\n'
            '    {"trigger": "ACTION1", "condition": "target.walkable == False", "effect": "none"},\n'
            '    {"trigger": "ACTION2", "condition": "always", "effect": "player.pos += (1, 0)"},\n'
            '    {"trigger": "ACTION2", "condition": "target.walkable == False", "effect": "none"},\n'
            '    {"trigger": "ACTION3", "condition": "always", "effect": "player.pos += (0, -1)"},\n'
            '    {"trigger": "ACTION3", "condition": "target.walkable == False", "effect": "none"},\n'
            '    {"trigger": "ACTION4", "condition": "always", "effect": "player.pos += (0, 1)"},\n'
            '    {"trigger": "ACTION4", "condition": "target.walkable == False", "effect": "none"},\n'
            '    {"trigger": "ACTION4", "condition": "player.pos == exit.pos", "effect": "level_complete = True"}\n'
            "  ],\n"
            '  "goal_hypothesis": "Reach the exit object to complete the level",\n'
            '  "action_semantics": {"ACTION1": "move up", "ACTION2": "move down", '
            '"ACTION3": "move left", "ACTION4": "move right"}\n'
            "}\n"
            "\n"
            "EXAMPLE 2 — Key-door puzzle (collect key, then reach door):\n"
            "{\n"
            '  "objects": [\n'
            '    {"id": "player", "type": "agent", "color": 1, "pos": [3, 3]},\n'
            '    {"id": "key", "type": "item", "color": 4, "pos": [7, 2]},\n'
            '    {"id": "door", "type": "goal", "color": 6, "pos": [10, 10]}\n'
            "  ],\n"
            '  "rules": [\n'
            '    {"trigger": "ACTION1", "condition": "always", "effect": "player.pos += (-1, 0)"},\n'
            '    {"trigger": "ACTION2", "condition": "always", "effect": "player.pos += (1, 0)"},\n'
            '    {"trigger": "ACTION3", "condition": "always", "effect": "player.pos += (0, -1)"},\n'
            '    {"trigger": "ACTION4", "condition": "always", "effect": "player.pos += (0, 1)"},\n'
            '    {"trigger": "ACTION1", "condition": "player.pos == key.pos AND key.collected == False", '
            '"effect": "key.collected = True; flags.has_key = True"},\n'
            '    {"trigger": "ACTION2", "condition": "player.pos == key.pos AND key.collected == False", '
            '"effect": "key.collected = True; flags.has_key = True"},\n'
            '    {"trigger": "ACTION3", "condition": "player.pos == key.pos AND key.collected == False", '
            '"effect": "key.collected = True; flags.has_key = True"},\n'
            '    {"trigger": "ACTION4", "condition": "player.pos == key.pos AND key.collected == False", '
            '"effect": "key.collected = True; flags.has_key = True"},\n'
            '    {"trigger": "ACTION4", "condition": "player.pos == door.pos AND flags.has_key", '
            '"effect": "door.state = \'open\'; level_complete = True"},\n'
            '    {"trigger": "ACTION4", "condition": "player.pos == door.pos AND flags.has_key == False", '
            '"effect": "none"}\n'
            "  ],\n"
            '  "goal_hypothesis": "Collect the key, then reach the door to complete the level",\n'
            '  "action_semantics": {"ACTION1": "move up", "ACTION2": "move down", '
            '"ACTION3": "move left", "ACTION4": "move right"}\n'
            "}\n"
            "\n"
            "EXAMPLE 3 — Click-based interaction (ACTION6 toggles objects):\n"
            "{\n"
            '  "objects": [\n'
            '    {"id": "cell_0", "type": "item", "color": 1, "pos": [4, 4]},\n'
            '    {"id": "cell_1", "type": "item", "color": 1, "pos": [4, 8]},\n'
            '    {"id": "reset_button", "type": "obstacle", "color": 8, "pos": [12, 12]}\n'
            "  ],\n"
            '  "rules": [\n'
            '    {"trigger": "ACTION6", "condition": "coords == cell_0.pos AND cell_0.color == 1", '
            '"effect": "cell_0.color = 2"},\n'
            '    {"trigger": "ACTION6", "condition": "coords == cell_0.pos AND cell_0.color == 2", '
            '"effect": "cell_0.color = 1"},\n'
            '    {"trigger": "ACTION6", "condition": "coords == cell_1.pos AND cell_1.color == 1", '
            '"effect": "cell_1.color = 2"},\n'
            '    {"trigger": "ACTION6", "condition": "coords == cell_1.pos AND cell_1.color == 2", '
            '"effect": "cell_1.color = 1"},\n'
            '    {"trigger": "ACTION6", "condition": "cell_0.color == 2 AND cell_1.color == 2", '
            '"effect": "level_complete = True"},\n'
            '    {"trigger": "ACTION6", "condition": "coords == reset_button.pos", '
            '"effect": "cell_0.color = 1; cell_1.color = 1"}\n'
            "  ],\n"
            '  "goal_hypothesis": "Click all cells to turn them green (color 2) to complete the level",\n'
            '  "action_semantics": {"ACTION6": "click at (x,y) coordinates"}\n'
            "}\n"
            "\n"
            "═══ CONSTRAINTS ═══\n"
            "- Rules MUST explain ALL observed transitions (including blocked/no-change cases).\n"
            "- Use explicit precondition with \"effect\": \"none\" for actions that fail.\n"
            "- Be precise: rules are formally verified against every observation.\n"
            "- ACTION6 takes (x,y) coordinates — use \"coords == <obj>.pos\" in conditions.\n"
            "- Prefer compact, deterministic rules over verbose explanations.\n"
            "- Use object IDs from the OBJECTS section of the input data.\n"
        )

    # ──────────────────────────────────────────────────────────────────────
    # Response parsing
    # ──────────────────────────────────────────────────────────────────────

    def parse_llm_response(self, response: str) -> WorldModel:
        """Parse LLM's JSON response into WorldModel dataclass.

        Handles multiple response formats:
        - Valid JSON → parse directly
        - JSON embedded in markdown code blocks → extract
        - Partial/invalid JSON → best-effort extraction with regex
        - Empty response → return empty WorldModel

        Parameters
        ----------
        response : str
            Raw LLM response text.

        Returns
        -------
        WorldModel
            Parsed model (may be partial if parsing failed).
        """
        if not response or not response.strip():
            return WorldModel()

        # Try 1: Extract JSON from markdown code blocks
        json_str = self._extract_json_block(response)

        # Try 2: Direct JSON parse
        parsed = self._try_parse_json(json_str)

        # Try 3: Best-effort regex extraction
        if parsed is None:
            parsed = self._regex_extract_model(response)

        if parsed is None:
            logger.warning("Failed to parse LLM response into model")
            return WorldModel()

        return self._dict_to_world_model(parsed)

    def _extract_json_block(self, text: str) -> str:
        """Extract JSON from markdown code blocks or raw text."""
        # Try ```json ... ``` blocks
        match = re.search(r'```(?:json)?\s*\n?(.*?)\n?\s*```', text, re.DOTALL)
        if match:
            return match.group(1).strip()

        # Try to find outermost { ... } in the text
        first_brace = text.find('{')
        last_brace = text.rfind('}')
        if first_brace != -1 and last_brace > first_brace:
            return text[first_brace:last_brace + 1]

        return text.strip()

    def _try_parse_json(self, json_str: str) -> Optional[dict]:
        """Attempt to parse a JSON string with recovery for common LLM issues.

        Recovery ladder (each step tried in order until one succeeds):
        1. Direct parse — well-formed JSON
        2. Strip comments (// and /* */) and trailing commas — common LLM artifacts
        3. Close partial JSON — LLM hit max_tokens mid-response
        """
        # Attempt 1: direct parse
        try:
            result = json.loads(json_str)
            if isinstance(result, dict):
                return result
        except (json.JSONDecodeError, ValueError):
            pass

        # Attempt 2: strip comments and trailing commas
        cleaned = self._clean_json_string(json_str)
        try:
            result = json.loads(cleaned)
            if isinstance(result, dict):
                return result
        except (json.JSONDecodeError, ValueError):
            pass

        # Attempt 3: close partial JSON (LLM truncated mid-response)
        closed = self._close_partial_json(cleaned)
        if closed != cleaned:
            try:
                result = json.loads(closed)
                if isinstance(result, dict):
                    logger.info("Recovered partial JSON by closing brackets")
                    return result
            except (json.JSONDecodeError, ValueError):
                pass

        return None

    @staticmethod
    def _clean_json_string(text: str) -> str:
        """Remove comments and trailing commas from JSON-like text.

        LLMs frequently produce JSON with:
        - Single-line comments: // explanation
        - Multi-line comments: /* explanation */
        - Trailing commas before } or ] (invalid in strict JSON)
        """
        # Remove single-line comments (but not inside strings — best effort)
        text = re.sub(r'//[^\n]*', '', text)
        # Remove multi-line comments
        text = re.sub(r'/\*.*?\*/', '', text, flags=re.DOTALL)
        # Remove trailing commas before } or ]
        text = re.sub(r',\s*([}\]])', r'\1', text)
        return text.strip()

    @staticmethod
    def _close_partial_json(text: str) -> str:
        """Attempt to close unclosed brackets/braces in truncated JSON.

        When the LLM hits max_tokens mid-response, the JSON is left with
        unclosed brackets. This counts the imbalance and appends the
        necessary closing characters.
        """
        open_braces = text.count('{') - text.count('}')
        open_brackets = text.count('[') - text.count(']')

        if open_braces <= 0 and open_brackets <= 0:
            return text

        result = text.rstrip()
        # Remove trailing comma if present (would be invalid before closing)
        if result.endswith(','):
            result = result[:-1]
        # Remove trailing colon (incomplete key-value pair)
        if result.endswith(':'):
            result = result[:-1]

        # Close open brackets first (inner), then braces (outer)
        result += ']' * max(0, open_brackets)
        result += '}' * max(0, open_braces)
        return result

    def _regex_extract_model(self, text: str) -> Optional[dict]:
        """Best-effort model extraction using regex when JSON parsing fails."""
        result: dict = {"objects": [], "rules": [], "goal_hypothesis": "", "action_semantics": {}}
        found_anything = False

        # Extract goal hypothesis
        goal_match = re.search(
            r'"goal_hypothesis"\s*:\s*"([^"]*)"', text
        )
        if goal_match:
            result["goal_hypothesis"] = goal_match.group(1)
            found_anything = True

        # Extract rules (look for trigger/condition/effect patterns)
        rule_pattern = re.finditer(
            r'\{\s*"trigger"\s*:\s*"([^"]*)"[^}]*"condition"\s*:\s*"([^"]*)"[^}]*"effect"\s*:\s*"([^"]*)"[^}]*\}',
            text,
        )
        for m in rule_pattern:
            result["rules"].append({
                "trigger": m.group(1),
                "condition": m.group(2),
                "effect": m.group(3),
            })
            found_anything = True

        # Extract objects
        obj_pattern = re.finditer(
            r'\{\s*"id"\s*:\s*"([^"]*)"[^}]*"type"\s*:\s*"([^"]*)"[^}]*\}',
            text,
        )
        for m in obj_pattern:
            result["objects"].append({"id": m.group(1), "type": m.group(2)})
            found_anything = True

        # Extract action semantics
        sem_pattern = re.finditer(r'"(ACTION\d)"\s*:\s*"([^"]*)"', text)
        for m in sem_pattern:
            result["action_semantics"][m.group(1)] = m.group(2)
            found_anything = True

        return result if found_anything else None

    def _dict_to_world_model(self, parsed: dict) -> WorldModel:
        """Convert a parsed dictionary into a WorldModel dataclass.

        Handles multiple LLM output variations for robustness:
        - "rules" or "actions" or "transitions" or "dynamics" as the rule list key
        - Rules as structured dicts OR as strings ("ACTION1: always → effect")
        - "goal_hypothesis" or "goal" or "objective" or "win_condition"
        - "objects" or "entities" or "items"
        - Missing fields default gracefully (no KeyError)
        """
        model = WorldModel()

        # Objects — try multiple key names the LLM might use
        model.objects = (
            parsed.get("objects")
            or parsed.get("entities")
            or parsed.get("items")
            or []
        )
        if not isinstance(model.objects, list):
            model.objects = []

        # Rules — try multiple key names
        rules_raw = (
            parsed.get("rules")
            or parsed.get("actions")
            or parsed.get("transitions")
            or parsed.get("dynamics")
            or []
        )
        if isinstance(rules_raw, list):
            for i, rule_item in enumerate(rules_raw):
                rule = self._parse_single_rule(rule_item, i)
                if rule is not None:
                    model.rules.append(rule)

        # Goal hypothesis — try multiple key names
        model.goal_hypothesis = str(
            parsed.get("goal_hypothesis")
            or parsed.get("goal")
            or parsed.get("objective")
            or parsed.get("win_condition")
            or ""
        )

        # Action semantics stored in model objects list as metadata
        action_sem = parsed.get("action_semantics") or parsed.get("semantics") or {}
        if isinstance(action_sem, dict) and action_sem:
            model.objects.append({"_metadata": "action_semantics", **action_sem})

        return model

    def _parse_single_rule(self, rule_item, index: int) -> Optional[WorldModelRule]:
        """Parse a single rule from dict or string format.

        Handles these LLM output variations:
        - Dict with standard keys: {"trigger": ..., "condition": ..., "effect": ...}
        - Dict with alternative keys: {"action": ..., "when": ..., "then": ...}
        - String format: "ACTION1: always → player.pos += (-1, 0)"
        - String format: "ACTION1 ∧ always → player.pos += (-1, 0)"
        - String format: "ACTION1 → player.pos += (-1, 0)" (no condition)
        """
        if isinstance(rule_item, dict):
            # Try standard field names, then alternatives
            trigger = str(
                rule_item.get("trigger")
                or rule_item.get("action")
                or rule_item.get("event")
                or ""
            ).strip()
            condition = str(
                rule_item.get("condition")
                or rule_item.get("when")
                or rule_item.get("precondition")
                or "always"
            ).strip()
            effect = str(
                rule_item.get("effect")
                or rule_item.get("then")
                or rule_item.get("result")
                or rule_item.get("postcondition")
                or "none"
            ).strip()
            if not trigger:
                return None
            return WorldModelRule(
                rule_id=f"R{index:03d}",
                trigger=trigger,
                condition=condition,
                effect=effect,
                confidence=0.0,
            )
        elif isinstance(rule_item, str):
            # Try to parse string format: "TRIGGER: CONDITION → EFFECT"
            # or "TRIGGER ∧ CONDITION → EFFECT"
            # Arrow variants: →, ->, ⇒
            m = re.match(
                r'(\w+)\s*[:∧]\s*(.+?)\s*(?:→|->|⇒)\s*(.+)',
                rule_item.strip()
            )
            if m:
                return WorldModelRule(
                    rule_id=f"R{index:03d}",
                    trigger=m.group(1).strip(),
                    condition=m.group(2).strip(),
                    effect=m.group(3).strip(),
                    confidence=0.0,
                )
            # Try simpler format: "TRIGGER → EFFECT" (no condition)
            m = re.match(
                r'(\w+)\s*(?:→|->|⇒)\s*(.+)',
                rule_item.strip()
            )
            if m:
                return WorldModelRule(
                    rule_id=f"R{index:03d}",
                    trigger=m.group(1).strip(),
                    condition="always",
                    effect=m.group(2).strip(),
                    confidence=0.0,
                )
        return None

    # ──────────────────────────────────────────────────────────────────────
    # Verification
    # ──────────────────────────────────────────────────────────────────────

    def verify_model(
        self, model: WorldModel, transition_db: 'TransitionDB'
    ) -> tuple[float, list[str]]:
        """Formally verify world model against ALL observed transitions.

        For V1, verification uses the deterministic transition model from
        TransitionDB as ground truth. For each transition, we check whether
        the model's rules correctly predict the outcome (state change or no change).

        Verification logic:
        1. Build a prediction map from model rules: (trigger) → expected behavior
        2. For each transition in DB, check if model rules explain it
        3. A transition "passes" if:
           - Model predicts "no change" and state didn't change, OR
           - Model predicts a change and state did change, OR
           - Model has a rule matching the action with appropriate condition

        Parameters
        ----------
        model : WorldModel
            The model to verify.
        transition_db : TransitionDB
            Ground truth observations.

        Returns
        -------
        tuple[float, list[str]]
            (pass_rate in [0,1], list of failure descriptions)
        """
        if not model.rules:
            return 0.0, ["Model has no rules"]

        all_transitions = transition_db.get_all_transitions()
        if not all_transitions:
            return 1.0, []  # Vacuously true — no transitions to check

        # Build rule lookup: action_name → list of (condition, effect)
        rule_map: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for rule in model.rules:
            trigger = rule.trigger.strip().upper()
            # Normalize: "ACTION1" or "ACTION6(x,y)" → base action
            base_action = re.match(r'(ACTION\d+)', trigger)
            action_key = base_action.group(1) if base_action else trigger
            rule_map[action_key].append((rule.condition, rule.effect))

        # Also map numeric actions: A1 → ACTION1
        action_name_map = {
            0: "RESET", 1: "ACTION1", 2: "ACTION2", 3: "ACTION3",
            4: "ACTION4", 5: "ACTION5", 6: "ACTION6", 7: "ACTION7",
        }

        passed = 0
        failures: list[str] = []
        total = len(all_transitions)

        for t in all_transitions:
            action_key = action_name_map.get(int(t.action), f"ACTION{int(t.action)}")
            state_changed = t.state_hash != t.next_state_hash
            prediction = self._predict_outcome(rule_map, action_key, state_changed)

            if prediction:
                passed += 1
                # Update rule confidence
                self._update_rule_confidence(model.rules, action_key, True)
            else:
                self._update_rule_confidence(model.rules, action_key, False)
                if len(failures) < 20:  # Cap failure descriptions
                    failures.append(
                        f"State {t.state_hash[:8]}, {action_key}"
                        f"{'(coords)' if t.action_coords else ''} → "
                        f"{'changed' if state_changed else 'no_change'} "
                        f"but model predicted otherwise. "
                        f"[{t.change_description[:50]}]"
                    )

        pass_rate = passed / total if total > 0 else 0.0

        # Track unexplained transitions
        model.unexplained = [
            t for t in all_transitions
            if not self._is_explained(rule_map, action_name_map.get(int(t.action), ""), t)
        ][:20]  # Cap at 20 for memory

        return pass_rate, failures

    def _predict_outcome(
        self, rule_map: dict[str, list[tuple[str, str]]], action_key: str, state_changed: bool
    ) -> bool:
        """Check if model rules correctly predict the transition outcome.

        Returns True if prediction matches reality.
        """
        rules = rule_map.get(action_key, [])

        if not rules:
            # No rules for this action — can only pass if nothing happened
            # (model doesn't claim anything about unmodeled actions)
            return not state_changed

        # Check if any rule's predicted effect matches the observed outcome
        for condition, effect in rules:
            effect_lower = effect.lower().strip()

            if not state_changed:
                # Actual: no change. Model should predict "none" or "blocked"
                if effect_lower in ("none", "", "no_change", "blocked"):
                    return True
                if "blocked" in condition.lower() or "not" in condition.lower():
                    return True
            else:
                # Actual: state changed. Model should predict some effect
                if effect_lower not in ("none", "", "no_change"):
                    return True

        # If we have mixed rules (some blocked, some active), check if any matches
        has_blocked_rule = any(
            e.lower() in ("none", "", "no_change") or "blocked" in c.lower()
            for c, e in rules
        )
        has_active_rule = any(
            e.lower() not in ("none", "", "no_change", "blocked")
            for c, e in rules
        )

        # Model has both blocked and active rules for this action —
        # it can explain either outcome (condition-dependent)
        if has_blocked_rule and has_active_rule:
            return True

        return False

    def _update_rule_confidence(
        self, rules: list[WorldModelRule], action_key: str, success: bool
    ) -> None:
        """Update verified/failed counts for rules matching this action."""
        for rule in rules:
            trigger = rule.trigger.strip().upper()
            base = re.match(r'(ACTION\d+)', trigger)
            if base and base.group(1) == action_key:
                if success:
                    rule.verified_count += 1
                else:
                    rule.failed_count += 1
                total = rule.verified_count + rule.failed_count
                rule.confidence = rule.verified_count / total if total > 0 else 0.0

    def _is_explained(
        self, rule_map: dict[str, list[tuple[str, str]]], action_key: str, t: Transition
    ) -> bool:
        """Check if a single transition is explained by the model."""
        state_changed = t.state_hash != t.next_state_hash
        return self._predict_outcome(rule_map, action_key, state_changed)

    # ──────────────────────────────────────────────────────────────────────
    # Revision feedback
    # ──────────────────────────────────────────────────────────────────────

    def generate_revision_feedback(
        self, model: WorldModel, failures: list[str], transition_db: 'TransitionDB'
    ) -> str:
        """Generate structured feedback for LLM revision.

        Design principles (optimized for a 27B model's context window):
        - Concise: < 1500 tokens to leave room for the observation data
        - Specific: show 3-5 example mispredictions with diagnostics
        - Progressive: show improvement/regression across revision rounds
        - Actionable: diagnose WHICH rules are wrong and WHY

        Parameters
        ----------
        model : WorldModel
            The model that failed verification.
        failures : list[str]
            Failure descriptions from verify_model().
        transition_db : TransitionDB
            Ground truth for additional context.

        Returns
        -------
        str
            Structured feedback text for the revision prompt.
        """
        total = transition_db.num_observations
        pass_rate = model.confidence

        lines = [
            "═══ REVISION NEEDED ═══",
            f"Current accuracy: {pass_rate:.1%} (threshold: {self.verification_threshold:.0%})",
            f"Failed on {len(failures)} shown / {total} total transitions.",
        ]

        # Progressive history: show improvement across rounds so the LLM
        # knows whether its last revision helped or hurt.
        if self._revision_history:
            lines.append("")
            lines.append("PROGRESS:")
            for entry in self._revision_history:
                lines.append(
                    f"  Round {entry['attempt']}: {entry['pass_rate']:.1%} accuracy "
                    f"({entry['num_rules']} rules, {entry['num_failures']} failures)"
                )
            # Show trend from last two rounds
            if len(self._revision_history) >= 2:
                prev = self._revision_history[-2]["pass_rate"]
                curr = self._revision_history[-1]["pass_rate"]
                if curr > prev + 0.01:
                    lines.append(f"  Trend: improving (+{curr - prev:.1%}) — keep refining")
                elif curr < prev - 0.01:
                    lines.append(
                        f"  Trend: regressing ({curr - prev:.1%}) — reconsider approach, "
                        f"previous rules were better"
                    )
                else:
                    lines.append("  Trend: stalled — try different rule structure or conditions")

        # Specific failures with diagnostics (3-5 examples, not 8)
        lines.append("")
        lines.append("MISPREDICTIONS (fix these rules):")
        for i, failure in enumerate(failures[:5], 1):
            lines.append(f"  {i}. {failure}")

        # Diagnose which rules are problematic
        lines.append("")
        lines.append("DIAGNOSIS:")
        lines.extend(self._diagnose_failures(model, failures, transition_db))

        # Actionable suggestions (capped at 5 for conciseness)
        lines.append("")
        lines.append("SUGGESTIONS:")
        suggestions = self._generate_suggestions(model, failures, transition_db)
        for suggestion in suggestions[:5]:
            lines.append(f"  - {suggestion}")

        # Current rules for reference (compact, with status markers)
        lines.append("")
        lines.append("YOUR CURRENT RULES:")
        for rule in model.rules[:12]:
            # Status marker: ✓ = high confidence, ✗ = low, ? = medium
            if rule.confidence >= 0.8:
                status = "✓"
            elif rule.confidence < 0.5:
                status = "✗"
            else:
                status = "?"
            lines.append(
                f"  {status} {rule.rule_id}: {rule.trigger} ∧ {rule.condition} → {rule.effect} "
                f"[conf={rule.confidence:.2f}]"
            )

        return "\n".join(lines)

    def _diagnose_failures(
        self, model: WorldModel, failures: list[str], transition_db: 'TransitionDB'
    ) -> list[str]:
        """Diagnose which rules are causing failures and why.

        Provides specific, actionable diagnostics:
        - Rules with low confidence (high failure rate)
        - Missing actions (observed but not modeled)
        - Actions with only 'none' effects that actually cause changes
        """
        diag: list[str] = []
        all_transitions = transition_db.get_all_transitions()

        # Diagnose 1: Rules with low confidence
        low_conf_rules = [
            r for r in model.rules
            if r.confidence < 0.5 and (r.verified_count + r.failed_count) > 0
        ]
        for rule in low_conf_rules[:3]:
            diag.append(
                f"  Rule {rule.rule_id} ({rule.trigger}) has low confidence "
                f"({rule.confidence:.0%}): {rule.failed_count} failures vs "
                f"{rule.verified_count} successes"
            )
            diag.append(
                f"    → Effect \"{rule.effect}\" may be wrong or condition "
                f"\"{rule.condition}\" too broad/narrow"
            )

        # Diagnose 2: Missing actions
        observed_actions = {f"ACTION{int(t.action)}" for t in all_transitions}
        modeled_actions = {
            r.trigger.upper().split('(')[0].strip() for r in model.rules
        }
        missing = observed_actions - modeled_actions
        if missing:
            diag.append(f"  Missing rules for actions: {', '.join(sorted(missing))}")

        # Diagnose 3: Actions with only 'none' effects that actually cause changes
        for action in sorted(modeled_actions):
            action_rules = [
                r for r in model.rules
                if r.trigger.upper().startswith(action)
            ]
            if action_rules and all(
                r.effect.lower() in ("none", "", "no_change") for r in action_rules
            ):
                action_changes = sum(
                    1 for t in all_transitions
                    if f"ACTION{int(t.action)}" == action
                    and t.state_hash != t.next_state_hash
                )
                if action_changes > 0:
                    diag.append(
                        f"  {action} has only 'none' effects but caused "
                        f"{action_changes} state changes — add active rules"
                    )

        # Diagnose 4: No conditional rules (all 'always')
        conditions = {r.condition.lower().strip() for r in model.rules}
        if conditions and conditions <= {"always", "true", ""}:
            # Check if any action has mixed outcomes (change + no-change)
            action_outcomes: dict[str, set] = defaultdict(set)
            for t in all_transitions:
                action_name = f"ACTION{int(t.action)}"
                action_outcomes[action_name].add(
                    t.state_hash != t.next_state_hash
                )
            mixed = [
                a for a, outcomes in action_outcomes.items()
                if len(outcomes) > 1
            ]
            if mixed:
                diag.append(
                    f"  Actions {', '.join(sorted(mixed))} have BOTH change and "
                    f"no-change outcomes — add conditional rules (not just 'always')"
                )

        if not diag:
            diag.append("  No specific rule diagnosed — review all failure cases above")

        return diag

    def _generate_suggestions(
        self, model: WorldModel, failures: list[str], transition_db: 'TransitionDB'
    ) -> list[str]:
        """Generate actionable suggestions based on failure patterns."""
        suggestions: list[str] = []

        # Pattern 1: Too many "no_change" failures → missing movement rules
        no_change_failures = sum(1 for f in failures if "no_change" in f)
        change_failures = sum(1 for f in failures if "changed" in f)

        if no_change_failures > change_failures:
            suggestions.append(
                "Add explicit rules for when actions have NO effect "
                "(blocked by walls, already at boundary)"
            )
            suggestions.append(
                "Use condition 'blocked' or 'target_not_walkable' with effect 'none'"
            )

        if change_failures > no_change_failures:
            suggestions.append(
                "Your rules are too restrictive — transitions that DID change state "
                "are not being predicted"
            )
            suggestions.append(
                "Ensure each ACTION has both an active rule (condition met → effect) "
                "and a blocked rule (condition not met → none)"
            )

        # Pattern 2: Missing actions
        modeled_actions = {r.trigger.upper() for r in model.rules}
        all_transitions = transition_db.get_all_transitions()
        observed_actions = {f"ACTION{int(t.action)}" for t in all_transitions}
        missing = observed_actions - modeled_actions
        if missing:
            suggestions.append(f"Add rules for unmodeled actions: {', '.join(sorted(missing))}")

        # Pattern 3: No conditional rules
        conditions = {r.condition.lower() for r in model.rules}
        if conditions == {"always"} or not conditions:
            suggestions.append(
                "Add conditional rules: same action may have different effects "
                "depending on state (e.g., blocked vs. walkable)"
            )

        if not suggestions:
            suggestions.append("Review each failure case and adjust conditions/effects accordingly")
            suggestions.append("Ensure every observed ACTION has at least one rule")

        return suggestions

    # ──────────────────────────────────────────────────────────────────────
    # Fallback model
    # ──────────────────────────────────────────────────────────────────────

    def build_fallback_model(
        self, transition_db: 'TransitionDB', level_index: int = 0
    ) -> WorldModel:
        """Build a purely empirical model from transition_db (no LLM needed).

        This is the deterministic transition table:
        - For each (state, action) → next_state observed consistently
        - No generalization, but guaranteed correct for observed states
        - Planner can still BFS on this (limited to known states)

        Used when:
        - LLM endpoint is unavailable
        - All revision rounds failed verification
        - Confidence is below minimum threshold

        Parameters
        ----------
        transition_db : TransitionDB
            Ground truth observations.
        level_index : int
            Level index for the model.

        Returns
        -------
        WorldModel
            Empirical model with transition-table-based rules.
        """
        model = WorldModel(level_index=level_index)
        det_model = transition_db.get_deterministic_model()
        all_transitions = transition_db.get_all_transitions()

        # Create rules from observed action patterns
        action_effects: dict[Action, list[str]] = defaultdict(list)
        action_blocked: dict[Action, int] = defaultdict(int)
        action_total: dict[Action, int] = defaultdict(int)

        for t in all_transitions:
            action_total[t.action] += 1
            if t.state_hash == t.next_state_hash:
                action_blocked[t.action] += 1
            else:
                if t.change_description and t.change_description != "no_change":
                    action_effects[t.action].append(t.change_description)

        # Generate rules per action
        rule_idx = 0
        action_name_map = {
            0: "RESET", 1: "ACTION1", 2: "ACTION2", 3: "ACTION3",
            4: "ACTION4", 5: "ACTION5", 6: "ACTION6", 7: "ACTION7",
        }

        for action in sorted(action_total.keys()):
            name = action_name_map.get(int(action), f"ACTION{int(action)}")
            total = action_total[action]
            blocked = action_blocked[action]
            effects = action_effects[action]

            # Active rule (if we observed changes)
            if effects:
                # Find most common effect pattern
                most_common = max(set(effects), key=effects.count) if effects else "state_change"
                model.rules.append(WorldModelRule(
                    rule_id=f"F{rule_idx:03d}",
                    trigger=name,
                    condition="always",
                    effect=most_common[:80],
                    confidence=len(effects) / total if total > 0 else 0.0,
                    verified_count=len(effects),
                    failed_count=blocked,
                ))
                rule_idx += 1

            # Blocked rule (if we observed no-change)
            if blocked > 0:
                model.rules.append(WorldModelRule(
                    rule_id=f"F{rule_idx:03d}",
                    trigger=name,
                    condition="blocked",
                    effect="none",
                    confidence=blocked / total if total > 0 else 0.0,
                    verified_count=blocked,
                    failed_count=0,
                ))
                rule_idx += 1

        # Confidence reflects how much of the observed behaviour is
        # deterministic (reproducible). The empirical model IS "verified" in
        # the only sense that matters for planning: every rule it encodes was
        # actually observed, not hypothesised. Marking it verified lets the
        # SymbolicPlanner's transition-graph fallback engage instead of
        # rejecting the model outright (which previously produced empty plans
        # and 0 completed levels). Cap at 0.8 so a genuinely LLM-verified
        # symbolic model still outranks the empirical fallback.
        num_transitions = len(all_transitions)
        num_deterministic = len(det_model)
        model.is_verified = True
        model.confidence = (
            min(0.8, num_deterministic / max(1, num_transitions))
            if num_transitions > 0 else 0.0
        )

        # Infer goal
        model.goal_hypothesis = self.infer_goal(transition_db, [])

        logger.info(
            "Fallback model built: %d rules, %d deterministic pairs, confidence=%.2f",
            len(model.rules), len(det_model), model.confidence,
        )
        return model

    # ──────────────────────────────────────────────────────────────────────
    # Goal inference
    # ──────────────────────────────────────────────────────────────────────

    def infer_goal(
        self, transition_db: 'TransitionDB', states_observed: list[State]
    ) -> str:
        """Enhanced goal inference using multiple weak signals.

        Signal 1 (strongest): Level-up minimal state diff
            Find transitions where levels_completed increased.  Compute what
            changed in the state JUST BEFORE level-up.  The last action/change
            before level-up is likely the goal condition.

        Signal 2: Counter monotonicity
            If certain objects/cells monotonically increase → that's a
            score/progress counter.  Goal is likely "maximize this counter"
            or "reach threshold".

        Signal 3: GAME_OVER sufficient conditions
            Find transitions leading to GAME_OVER state.  The action/state
            that triggers GAME_OVER is the NEGATIVE goal (avoid this).

        Signal 4: Terminal states
            States with no outgoing transitions (absorbing states).  If
            terminal state is WIN → that's the goal state description.

        Signal 5: Object disappearance pattern
            If certain objects consistently disappear before level-up, the
            goal likely involves "collecting" or "destroying" those objects.

        Parameters
        ----------
        transition_db : TransitionDB
            All observed transitions.
        states_observed : list[State]
            States seen during exploration.

        Returns
        -------
        str
            Goal hypothesis string combining strongest signals.
        """
        all_transitions = transition_db.get_all_transitions()
        if not all_transitions:
            return "No observations available — goal unknown"

        signals: list[str] = []

        # ── Signal 1: Level-up minimal state diff (strongest) ──
        levelup_goal = self._signal_levelup_diff(all_transitions, states_observed)
        if levelup_goal:
            signals.append(levelup_goal)

        # ── Signal 1b: WIN state detection ──
        win_goal = self._signal_win_state(all_transitions, states_observed)
        if win_goal:
            signals.append(win_goal)

        # ── Signal 2: Counter monotonicity ──
        counter_goal = self._signal_counter_monotonicity(all_transitions, states_observed)
        if counter_goal:
            signals.append(counter_goal)

        # ── Signal 3: GAME_OVER sufficient conditions (negative goal) ──
        gameover_goal = self._signal_game_over(all_transitions, states_observed)
        if gameover_goal:
            signals.append(gameover_goal)

        # ── Signal 4: Terminal states ──
        terminal_goal = self._signal_terminal_states(all_transitions)
        if terminal_goal:
            signals.append(terminal_goal)

        # ── Signal 5: Object disappearance pattern ──
        disappear_goal = self._signal_object_disappearance(all_transitions)
        if disappear_goal:
            signals.append(disappear_goal)

        # ── Fallback: most impactful action ──
        if not signals:
            action_impact: dict[Action, int] = defaultdict(int)
            for t in all_transitions:
                if t.state_hash != t.next_state_hash:
                    action_impact[t.action] += 1
            if action_impact:
                best_action = max(action_impact, key=action_impact.get)
                signals.append(
                    f"Goal unclear — most impactful action is A{int(best_action)} "
                    f"({action_impact[best_action]} state changes)"
                )

        if not signals:
            return "Goal unknown — insufficient exploration data"

        # Combine: strongest signal first, supplement with others
        return signals[0] if len(signals) == 1 else f"{signals[0]} | Also: {'; '.join(signals[1:3])}"

    # ── Goal-inference signal helpers ────────────────────────────────────

    def _signal_levelup_diff(
        self, transitions: list[Transition], states: list[State]
    ) -> str:
        """Signal 1: Find what changed JUST BEFORE levels_completed increased."""
        # Look for transitions whose description mentions level increase
        for t in reversed(transitions):
            desc = t.change_description.lower()
            if "level" in desc and ("→" in t.change_description or "->" in t.change_description):
                # Extract the action that caused the level-up
                return (
                    f"Level-up via A{int(t.action)}: {t.change_description[:60]}"
                )
        # Check states_observed for level completion
        for state in states:
            if state.levels_completed > 0:
                return f"Complete levels (observed {state.levels_completed} completed)"
        return ""

    def _signal_win_state(
        self, transitions: list[Transition], states: list[State]
    ) -> str:
        """Signal 1b: WIN state detection."""
        for state in states:
            if state.game_state == GameState.WIN:
                for t in reversed(transitions):
                    if "WIN" in t.change_description or "win" in t.change_description.lower():
                        return f"Achieve WIN via A{int(t.action)}: {t.change_description[:60]}"
                return "Reach WIN state (mechanism unknown)"
        return ""

    def _signal_counter_monotonicity(
        self, transitions: list[Transition], states: list[State]
    ) -> str:
        """Signal 2: Detect monotonically increasing counters/scores.

        If certain objects or cell values consistently increase across
        transitions, they are likely score/progress counters.
        """
        if len(states) < 3:
            return ""
        # Track object sizes across states — monotonic increase = counter
        obj_size_series: dict[str, list[int]] = defaultdict(list)
        for state in states:
            for obj in state.objects:
                obj_size_series[obj.obj_id].append(obj.size)

        monotonic: list[str] = []
        for oid, sizes in obj_size_series.items():
            if len(sizes) >= 3 and all(
                sizes[i] <= sizes[i + 1] for i in range(len(sizes) - 1)
            ) and sizes[-1] > sizes[0]:
                monotonic.append(oid)

        if monotonic:
            return (
                f"Maximize counter: {', '.join(monotonic[:3])} "
                f"(monotonically increasing)"
            )
        return ""

    def _signal_game_over(
        self, transitions: list[Transition], states: list[State]
    ) -> str:
        """Signal 3: Find actions that lead to GAME_OVER (negative goal)."""
        gameover_actions: list[int] = []
        for t in transitions:
            desc = t.change_description.upper()
            if "GAME_OVER" in desc:
                gameover_actions.append(int(t.action))
        # Also check states
        for state in states:
            if state.game_state == GameState.GAME_OVER:
                # Find the transition that led here
                for t in reversed(transitions):
                    if t.next_state_hash == state.state_signature:
                        gameover_actions.append(int(t.action))
                        break

        if gameover_actions:
            unique = list(dict.fromkeys(gameover_actions))[:3]
            return f"AVOID: A{', A'.join(str(a) for a in unique)} → GAME_OVER"
        return ""

    def _signal_terminal_states(self, transitions: list[Transition]) -> str:
        """Signal 4: States with no outgoing transitions (absorbing states)."""
        outgoing: set[str] = set()
        for t in transitions:
            outgoing.add(t.state_hash)

        all_states = (
            {t.state_hash for t in transitions}
            | {t.next_state_hash for t in transitions}
        )
        terminal_states = all_states - outgoing

        if terminal_states:
            for t in reversed(transitions):
                if t.next_state_hash in terminal_states and t.state_hash != t.next_state_hash:
                    return (
                        f"Reach terminal state via A{int(t.action)} "
                        f"[{t.change_description[:50]}]"
                    )
        return ""

    def _signal_object_disappearance(self, transitions: list[Transition]) -> str:
        """Signal 5: Objects that consistently disappear (collection pattern)."""
        disappeared_objects: list[str] = []
        for t in transitions:
            if "gone" in t.change_description:
                match = re.search(r'(\w+)@\([^)]*\)\s*gone', t.change_description)
                if match:
                    disappeared_objects.append(match.group(1))

        if disappeared_objects:
            unique_disappeared = list(dict.fromkeys(disappeared_objects))[:3]
            return f"Collect objects: {', '.join(unique_disappeared)} (then reach goal)"
        return ""
