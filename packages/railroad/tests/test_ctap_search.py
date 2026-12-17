"""ctap_search (include/railroad/ctap_search.hpp): waits of a chosen length, an end term at the goal, focal search."""

from dataclasses import dataclass

from railroad._bindings import advance_to, advance_trace, ctap_search, timed_astar_search
from railroad.core import Effect, LiteralGoal, Operator, State, transition
from railroad.core import Fluent as F
from railroad.operators import construct_move_operator

R = "r1"
TIMES = {("a", "x"): 10.0, ("a", "b"): 5.0, ("b", "x"): 15.0}


def travel(r, a, b):
    return TIMES.get((a, b)) or TIMES.get((b, a)) or 100.0


def moves():
    return construct_move_operator(travel).instantiate({"robot": [R], "location": ["a", "b", "x"]})


@dataclass(frozen=True, eq=False)
class Node:
    state: State


class Model:
    """Cost = elapsed time; stopping is allowed where `goal` holds and costs `stop(state)`."""

    def __init__(self, goal, stop=lambda s: 0.0, waits=()):
        self.goal, self.stop, self.waits = goal, stop, list(waits)

    def make(self, parent, move, state):
        return Node(state)

    def step_cost(self, s, move, s2):
        return s2.state.time - s.state.time

    def heuristic(self, s):
        return 0.0

    def idle_cost(self, s, t0, t1):
        return t1 - t0  # waiting costs what any other elapsed time costs

    def is_goal(self, s):
        return self.goal(s.state)

    def terminal_cost(self, s):
        return self.stop(s.state)

    def key_extra(self, s):
        return 0

    def wait_times(self, s):
        return self.waits


def start():
    return State(0.0, {F(f"free {R}"), F(f"at {R} a")})


def names(plan):
    return [m if isinstance(m, float) else m.name for m in plan]


def test_matches_timed_astar_without_waits_or_stop_costs():
    actions = moves()
    at_x = lambda s: f"at {R} x" in s.fluent_names
    r = ctap_search(Node(start()), actions, Model(at_x))
    ref = timed_astar_search(
        start(), LiteralGoal(F(f"at {R} x")), actions, lambda s: 0.0, lambda s, a, s2: s2.time - s.time
    )
    assert r["success"] and r["cost"] == ref["cost"] == 10.0
    assert names(r["plan"]) == [actions[i].name for i in ref["plan"]] == [f"move {R} a x"]


def bake():
    """bake: busy 5, then the oven is hot at 8."""
    busy = Effect(0, resulting_fluents={F("not free ?r")})
    done = Effect(5, resulting_fluents={F("free ?r")})
    hot = Effect(8, resulting_fluents={F("hot")})
    op = Operator("bake", [("?r", "robot")], [F("free ?r")], [busy, done, hot])
    return op.instantiate({"robot": [R]})


def test_advance_to_fires_effects_due_by_u():
    (a,) = bake()
    (s1, _), = transition(start(), a)
    assert s1.time == 5.0 and "hot" not in s1.fluent_names
    assert advance_to(s1, 6.0).time == 6.0 and "hot" not in advance_to(s1, 6.0).fluent_names
    s8 = advance_to(s1, 8.0)
    assert s8.time == 8.0 and "hot" in s8.fluent_names and not s8.upcoming_effects


def test_advance_to_agrees_with_transition_at_the_free_time():
    (a,) = bake()
    s = start().copy()
    for e in a.effects:
        s.queue_effect(e)
    (via_transition, _), = transition(start(), a)
    via_advance = advance_to(s, 5.0)
    assert via_advance.time == via_transition.time and via_advance.fluent_names == via_transition.fluent_names


def test_advance_trace_lists_the_states_passed_through():
    (a,) = bake()
    s = start().copy()
    for e in a.effects:
        s.queue_effect(e)
    end, trace = advance_trace(s, 10.0)
    assert [x.time for x in trace] == [0.0, 5.0, 8.0, 10.0]
    assert f"free {R}" not in trace[0].fluent_names and "hot" in trace[-1].fluent_names and end.time == 10.0



def test_goal_test_ends_the_plan_where_the_goal_first_holds():
    """A goal node is not expanded: the goal holds at the start, so the plan is empty and pays the end term."""
    m = Model(lambda s: True, stop=lambda s: 0.0 if "hot" in s.fluent_names else 20.0)
    r = ctap_search(Node(start()), bake(), m)
    assert r["success"] and r["plan"] == [] and r["cost"] == 20.0




def test_wait_until_a_named_time():
    """The goal holds only once the clock reaches 3, a time the model names: the plan is one wait until then."""
    m = Model(lambda s: s.time >= 3.0, waits=[3.0])
    r = ctap_search(Node(start()), [], m)
    assert r["success"] and r["plan"] == [3.0] and r["cost"] == 3.0

def test_an_effect_due_now_can_fire_with_a_wait_of_length_zero():
    """A state at the very end of a piece: the clock is at 8 and `hot` is due at 8 but has not fired."""
    (a,) = bake()
    (s1, _), = transition(start(), a)
    s = State(8.0, s1.fluents, s1.upcoming_effects)
    m = Model(lambda st: "hot" in st.fluent_names)
    r = ctap_search(Node(s), [], m)
    assert r["success"] and r["plan"] == [8.0] and r["cost"] == 0.0


def test_a_committed_robot_can_only_wait_until_it_is_free():
    (a,) = bake()
    s = start().copy()
    for e in a.effects:
        s.queue_effect(e)
    s = advance_to(s, 1.0)  # mid-action: not free until 5
    m = Model(lambda st: f"free {R}" in st.fluent_names)
    r = ctap_search(Node(s), [a], m)
    assert r["success"] and r["plan"] == [5.0] and r["cost"] == 4.0


def test_focal_search_stays_within_its_bound():
    actions = moves()
    m = Model(lambda s: f"at {R} x" in s.fluent_names)
    m.secondary = lambda s: -s.state.time  # prefers late states: the worst ordering it could get
    r = ctap_search(Node(start()), actions, m, epsilon=0.5)
    assert r["success"] and r["cost"] <= 1.5 * 10.0
