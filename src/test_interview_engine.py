from interview_engine import InterviewConfig, InterviewState

config = InterviewConfig(
    max_questions=2,
    max_follow_ups_per_question=1,
)

state = InterviewState(config=config)
state.start_interview()

# Register first main question.
print("Main question 1:", state.set_current_question(
    "Explain HashMap",
    is_follow_up=False,
))

# Register first follow-up.
print("Follow-up 1:", state.set_current_question(
    "How does HashMap handle collisions?",
    is_follow_up=True,
))

# Try a second follow-up. This must be rejected.
print("Follow-up 2:", state.set_current_question(
    "Explain treeification",
    is_follow_up=True,
))

# Register second (final) main question.
print("Main question 2:", state.set_current_question(
    "Explain Spring Boot",
    is_follow_up=False,
))

# The final main question must still allow its one follow-up.
print("Final follow-up:", state.set_current_question(
    "How does Spring Boot auto-configuration work?",
    is_follow_up=True,
))

# A third main question exceeds max_questions and must be rejected.
print("Main question 3:", state.set_current_question(
    "Explain microservices",
    is_follow_up=False,
))

print()
print("Main questions asked:", state.main_questions_asked)
print("Total questions asked:", len(state.asked_questions))
print("Interview status:", state.status)
