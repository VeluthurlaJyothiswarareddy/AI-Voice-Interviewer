from dataclasses import dataclass, field
from enum import Enum
from time import monotonic

MIN_SCORE = 0
MAX_SCORE = 10


class NextAction(str, Enum):
    """What the interviewer should do after a question has been resolved."""

    FOLLOW_UP = "follow_up"
    NEXT_QUESTION = "next_question"
    COMPLETE = "complete"


@dataclass
class InterviewConfig:
    topic: str = "Technical"
    skill_areas: list[str] = field(
        default_factory=lambda: [
            "Java",
            "Spring Boot",
            "Microservices",
            "System Design",
        ]
    )
    duration_minutes: int = 30
    max_questions: int = 6
    max_follow_ups_per_question: int = 1


@dataclass
class AnswerEvaluation:
    question: str
    candidate_answer: str
    score: int
    strengths: str
    knowledge_gaps: str
    follow_up_needed: bool


@dataclass
class InterviewState:
    config: InterviewConfig = field(default_factory=InterviewConfig)
    answers: list[AnswerEvaluation] = field(default_factory=list)
    asked_questions: list[str] = field(default_factory=list)
    skipped_questions: list[str] = field(default_factory=list)

    main_questions_asked: int = 0
    follow_ups_asked_for_current_question: int = 0
    current_main_question: str = ""
    current_question: str = ""
    current_question_is_follow_up: bool = False
    # True from the moment a question is registered until it is answered or
    # skipped. Answers can only be recorded while this is True.
    awaiting_answer: bool = False
    status: str = "not_started"
    started_at: float | None = None

    def start_interview(self):
        self.status = "in_progress"
        self.started_at = monotonic()

    def is_time_expired(self) -> bool:
        if self.started_at is None:
            return False
        return monotonic() - self.started_at >= self.config.duration_minutes * 60

    def get_next_difficulty(self) -> str:
        if self.main_questions_asked < 2:
            return "Easy"
        elif self.main_questions_asked < 4:
            return "Medium"
        else:
            return "Hard"

    def should_continue(self) -> bool:
        """True if another main question may be asked."""
        return (
            self.status == "in_progress"
            and not self.is_time_expired()
            and self.main_questions_asked < self.config.max_questions
        )

    def can_ask_follow_up(self) -> bool:
        """True if a follow-up to the current main question may be asked.

        Independent of the main-question limit, so the final main question
        can still get its permitted follow-up.
        """
        return (
            self.status == "in_progress"
            and not self.is_time_expired()
            and self.main_questions_asked > 0
            and self.follow_ups_asked_for_current_question
            < self.config.max_follow_ups_per_question
        )

    def set_current_question(
        self,
        question: str,
        is_follow_up: bool = False,
    ) -> bool:
        """Register a main question or follow-up question."""
        if not question.strip():
            return False

        if self.status != "in_progress" or self.is_time_expired():
            return False

        if is_follow_up:
            if not self.can_ask_follow_up():
                return False
            self.follow_ups_asked_for_current_question += 1
        else:
            if not self.should_continue():
                return False
            self.current_main_question = question
            self.follow_ups_asked_for_current_question = 0
            self.main_questions_asked += 1

        self.current_question = question
        self.current_question_is_follow_up = is_follow_up
        self.awaiting_answer = True
        self.asked_questions.append(question)
        return True

    @staticmethod
    def is_valid_score(score: int) -> bool:
        return MIN_SCORE <= score <= MAX_SCORE

    def can_record_answer(self) -> bool:
        """True if a registered question is waiting for the candidate's answer.

        Deliberately ignores the timer: an answer the candidate was giving when
        time ran out is still recorded, and next_action() then completes the
        interview.
        """
        return self.status == "in_progress" and self.awaiting_answer

    def record_answer(self, evaluation: AnswerEvaluation) -> bool:
        """Record an evaluated answer to the current question.

        Returns False, and records nothing, if no question is awaiting an
        answer or the score is outside the rubric.
        """
        if not self.can_record_answer() or not self.is_valid_score(evaluation.score):
            return False

        self.answers.append(evaluation)
        self.awaiting_answer = False
        return True

    def record_skipped_question(self, question: str):
        self.skipped_questions.append(question)
        self.awaiting_answer = False

    def next_action(self, follow_up_requested: bool) -> NextAction:
        """Decide what happens after the current question has been resolved.

        The LLM only *requests* a follow-up; Python decides whether one is
        allowed. This is checked before the main-question limit so the final
        main question can still get its permitted follow-up.
        """
        if self.status != "in_progress" or self.is_time_expired():
            return NextAction.COMPLETE

        if follow_up_requested and self.can_ask_follow_up():
            return NextAction.FOLLOW_UP

        if self.should_continue():
            return NextAction.NEXT_QUESTION

        return NextAction.COMPLETE

    def finish_interview(self):
        self.status = "completed"

    def get_average_score(self) -> float:
        if not self.answers:
            return 0.0
        return sum(answer.score for answer in self.answers) / len(self.answers)
