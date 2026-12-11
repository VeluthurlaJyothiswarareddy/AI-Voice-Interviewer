"""Unit tests for the interview business rules. No LiveKit or LLM involved."""

from time import monotonic

import pytest

from interview_engine import (
    AnswerEvaluation,
    InterviewConfig,
    InterviewState,
    NextAction,
)


def make_state(max_questions: int = 6, duration_minutes: int = 30) -> InterviewState:
    state = InterviewState(
        config=InterviewConfig(
            max_questions=max_questions,
            duration_minutes=duration_minutes,
            max_follow_ups_per_question=1,
        )
    )
    state.start_interview()
    return state


def evaluation(score: int = 7, follow_up_needed: bool = False) -> AnswerEvaluation:
    return AnswerEvaluation(
        question="q",
        candidate_answer="an attempted answer",
        score=score,
        strengths="s",
        knowledge_gaps="g",
        follow_up_needed=follow_up_needed,
    )


def expire(state: InterviewState) -> None:
    """Move the start time back so the configured duration has elapsed."""
    state.started_at = monotonic() - state.config.duration_minutes * 60 - 1


# ---------- Question tracking ----------


def test_questions_rejected_before_interview_starts():
    state = InterviewState()
    assert state.set_current_question("Explain HashMap") is False


def test_first_main_question_is_tracked_and_awaits_answer():
    state = make_state()
    assert state.get_next_difficulty() == "Easy"
    assert state.set_current_question("Explain HashMap") is True
    assert state.main_questions_asked == 1
    assert state.awaiting_answer is True
    assert state.current_question_is_follow_up is False


def test_empty_question_rejected():
    state = make_state()
    assert state.set_current_question("   ") is False
    assert state.main_questions_asked == 0


def test_difficulty_progression_across_main_questions():
    state = make_state()
    seen = []
    for i in range(6):
        seen.append(state.get_next_difficulty())
        state.set_current_question(f"Question {i + 1}")
    assert seen == ["Easy", "Easy", "Medium", "Medium", "Hard", "Hard"]


def test_one_follow_up_allowed_and_does_not_count_as_main():
    state = make_state()
    state.set_current_question("Explain HashMap")
    assert state.set_current_question("How are collisions handled?", is_follow_up=True)
    assert state.main_questions_asked == 1
    assert state.current_question_is_follow_up is True


def test_second_follow_up_rejected():
    state = make_state()
    state.set_current_question("Explain HashMap")
    state.set_current_question("Collisions?", is_follow_up=True)
    assert state.set_current_question("Treeification?", is_follow_up=True) is False


def test_follow_up_counter_resets_on_next_main_question():
    state = make_state()
    state.set_current_question("Q1")
    state.set_current_question("Q1 follow-up", is_follow_up=True)
    state.set_current_question("Q2")
    assert state.set_current_question("Q2 follow-up", is_follow_up=True) is True


def test_follow_up_rejected_before_any_main_question():
    state = make_state()
    assert state.set_current_question("Follow-up?", is_follow_up=True) is False


def test_final_main_question_still_allows_its_follow_up():
    state = make_state(max_questions=2)
    state.set_current_question("Q1")
    state.set_current_question("Q2")
    assert state.should_continue() is False
    assert state.set_current_question("Q2 follow-up", is_follow_up=True) is True


def test_main_question_beyond_limit_rejected():
    state = make_state(max_questions=2)
    state.set_current_question("Q1")
    state.set_current_question("Q2")
    assert state.set_current_question("Q3") is False
    assert state.main_questions_asked == 2


# ---------- Answer recording ----------


def test_answer_rejected_when_no_question_is_awaiting():
    # Covers an acknowledgement like "Good" being scored before any question.
    state = make_state()
    assert state.record_answer(evaluation()) is False
    assert state.answers == []


def test_second_answer_to_same_question_rejected():
    # Covers "Good" after a real answer being recorded as a second answer.
    state = make_state()
    state.set_current_question("Q1")
    assert state.record_answer(evaluation()) is True
    assert state.awaiting_answer is False
    assert state.record_answer(evaluation(score=0)) is False
    assert len(state.answers) == 1


@pytest.mark.parametrize("score", [-1, 11])
def test_out_of_range_score_rejected(score):
    state = make_state()
    state.set_current_question("Q1")
    assert state.record_answer(evaluation(score=score)) is False
    assert state.awaiting_answer is True  # still waiting for a valid record


def test_answer_rejected_after_interview_finished():
    state = make_state()
    state.set_current_question("Q1")
    state.finish_interview()
    assert state.record_answer(evaluation()) is False


def test_answer_in_progress_when_time_expires_is_still_recorded():
    state = make_state()
    state.set_current_question("Q1")
    expire(state)
    assert state.record_answer(evaluation()) is True


def test_skipped_question_recorded_without_score():
    state = make_state()
    state.set_current_question("Q1")
    state.record_skipped_question("Q1")
    assert state.skipped_questions == ["Q1"]
    assert state.answers == []
    assert state.awaiting_answer is False


def test_average_score():
    state = make_state()
    assert state.get_average_score() == 0.0
    for score in (6, 8, 10):
        state.set_current_question(f"Q{score}")
        state.record_answer(evaluation(score=score))
    assert state.get_average_score() == pytest.approx(8.0)


# ---------- Next action ----------


def test_next_action_follow_up_when_requested_and_allowed():
    state = make_state()
    state.set_current_question("Q1")
    state.record_answer(evaluation(follow_up_needed=True))
    assert state.next_action(follow_up_requested=True) is NextAction.FOLLOW_UP


def test_next_action_moves_on_after_follow_up_already_used():
    state = make_state()
    state.set_current_question("Q1")
    state.set_current_question("Q1 follow-up", is_follow_up=True)
    state.record_answer(evaluation())
    assert state.next_action(follow_up_requested=True) is NextAction.NEXT_QUESTION


def test_next_action_next_question_when_no_follow_up_requested():
    state = make_state()
    state.set_current_question("Q1")
    state.record_answer(evaluation())
    assert state.next_action(follow_up_requested=False) is NextAction.NEXT_QUESTION


def test_final_question_flow_follow_up_then_complete():
    state = make_state(max_questions=1)
    state.set_current_question("Q1")
    state.record_answer(evaluation(follow_up_needed=True))
    # Final main question: the follow-up is still allowed...
    assert state.next_action(follow_up_requested=True) is NextAction.FOLLOW_UP
    state.set_current_question("Q1 follow-up", is_follow_up=True)
    state.record_answer(evaluation())
    # ...and only after it is answered does the interview complete.
    assert state.next_action(follow_up_requested=True) is NextAction.COMPLETE


def test_final_question_without_follow_up_completes():
    state = make_state(max_questions=1)
    state.set_current_question("Q1")
    state.record_answer(evaluation())
    assert state.next_action(follow_up_requested=False) is NextAction.COMPLETE


# ---------- Duration and completion ----------


def test_duration_expiry_blocks_questions_and_completes():
    state = make_state()
    state.set_current_question("Q1")
    state.record_answer(evaluation(follow_up_needed=True))
    expire(state)
    assert state.is_time_expired() is True
    assert state.should_continue() is False
    assert state.set_current_question("Q2") is False
    assert state.next_action(follow_up_requested=True) is NextAction.COMPLETE


def test_finished_interview_blocks_everything():
    state = make_state()
    state.finish_interview()
    assert state.status == "completed"
    assert state.should_continue() is False
    assert state.can_ask_follow_up() is False
    assert state.set_current_question("Q1") is False
    assert state.next_action(follow_up_requested=False) is NextAction.COMPLETE
