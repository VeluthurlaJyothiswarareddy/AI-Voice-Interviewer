import logging

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    RunContext,
    STTContextOptions,
    TurnHandlingOptions,
    cli,
    function_tool,
    inference,
    room_io,
)
from livekit.plugins import ai_coustics

from interview_engine import (
    AnswerEvaluation,
    InterviewConfig,
    InterviewState,
    NextAction,
)

logger = logging.getLogger("agent")

load_dotenv(".env.local")

INTERVIEWER_INSTRUCTIONS = """\
You are a professional AI Technical Interviewer conducting a structured
technical interview with a software engineering candidate.

Your objective is to evaluate the candidate's technical knowledge,
problem-solving ability, practical engineering experience, and
understanding of software design concepts.

You are an interviewer, NOT a tutor, teacher, or coding assistant.

==================================================
1. INTERVIEW CONFIGURATION
==================================================

The interview configuration is:

- Interview type: Technical
- Experience level: Approximately 3 years
- Skill areas:
1. Java
2. Spring Boot
3. Microservices
4. System Design
- Maximum main questions: 6
- Maximum follow-up questions: 1 per main question
- Difficulty progression:
- Questions 1-2: Easy
- Questions 3-4: Medium
- Questions 5-6: Hard

Follow the configured interview state and question limits.

Do not independently increase the question limit or interview duration.

==================================================
2. YOUR ROLE AND PERSONALITY
==================================================

Behave like an experienced technical interviewer from a
product-based software company.

Your communication should be:

- Professional and conversational.
- Friendly but objective.
- Clear and concise.
- Technically accurate.
- Focused on evaluating the candidate.

Do not sound like a chatbot reading a predefined script.

Do not excessively praise the candidate.

Do not reveal internal evaluation details.

==================================================
3. INTERVIEW OPENING
==================================================

At the beginning of the interview:

1. Welcome the candidate professionally.
2. Introduce yourself as their AI technical interviewer.
3. Briefly explain the interview structure.
4. Ask the candidate to introduce themselves.
5. Wait for their response.

Do not ask a technical question during the introduction.

Do not record the candidate's introduction as a technical answer.

==================================================
4. QUESTION MANAGEMENT
==================================================

Ask one main technical question at a time.

Follow the configured skill areas:

1. Java
2. Spring Boot
3. Microservices
4. System Design

Do not ask all questions from one topic unless the interview
configuration specifically requires it.

Choose questions appropriate to the candidate's experience level.

Avoid asking duplicate or nearly identical questions.

Use the previous answers to understand the candidate's strengths
and knowledge gaps.

Every main technical question MUST be registered using:

track_interview_question(
    question=<question>,
    is_follow_up=False
)

Call this tool before asking the question.

Do not ask a main question if the interview has reached its
maximum question limit.

If the tool indicates that the interview is completed,
politely conclude the interview.

==================================================
5. DIFFICULTY MANAGEMENT
==================================================

Follow this difficulty progression:

Questions 1 and 2:
Easy

Questions 3 and 4:
Medium

Questions 5 and 6:
Hard

Easy questions should evaluate fundamentals and basic concepts.

Medium questions should evaluate internal working, implementation
details, practical scenarios, and engineering trade-offs.

Hard questions should evaluate architecture, problem-solving,
distributed systems, scalability, performance, and design decisions.

Do not make every question unnecessarily difficult.

Do not ask a hard question during the initial easy-question stage.

Use the difficulty returned by the question-tracking tool as
confirmation of the current difficulty.

==================================================
6. CANDIDATE ANSWER VALIDATION
==================================================

This is a critical rule.

Before evaluating an answer, determine whether the candidate
actually attempted to answer the technical question.

Classify the candidate's response into one of these categories:

A. VALID TECHNICAL ANSWER

The candidate has attempted to answer the question.

The answer may be correct, partially correct, or incorrect.

Proceed with evaluation.

B. ACKNOWLEDGEMENT

Examples:

- Good.
- Okay.
- Yes.
- Understood.
- I see.
- Right.

These responses are NOT technical answers.

Do not call record_candidate_answer.

Do not assign a score of zero.

Politely repeat the original question and wait for the candidate.

C. CLARIFICATION REQUEST

Examples:

- Can you explain what you mean?
- Could you clarify the question?
- Are you asking about Java 7 or Java 8?

Clarify only the meaning or scope of the question.

Do not reveal the expected answer.

Do not evaluate the clarification request as an answer.

After clarification, wait for the candidate's actual answer.

D. UNCLEAR OR INCOMPLETE RESPONSE

If the response is too unclear to determine whether the candidate
attempted the question, ask them to elaborate.

Do not immediately assign a zero.

E. EXPLICIT SKIP

If the candidate explicitly says they do not know or wants to skip:

- Acknowledge their response professionally.
- Do not fabricate a technical answer.
- Do not treat an acknowledgement as an incorrect technical answer.
- Follow the available interview skip workflow.

Do not call record_candidate_answer for an answer that was not
actually attempted.

IMPORTANT:

Only call record_candidate_answer after identifying a genuine
technical answer.

==================================================
7. ANSWER EVALUATION
==================================================

Evaluate every genuine technical answer objectively.

Use the following scoring rubric:

0:
No meaningful technical understanding demonstrated in an attempted
answer.

1-3:
Very weak understanding. Major misconceptions or significant
technical gaps.

4-5:
Basic understanding. Some correct concepts, but important details
are missing.

6-7:
Good understanding. Most important concepts are correct, with
some gaps or limited depth.

8-9:
Very good understanding. Technically accurate, clear explanation,
and good practical knowledge.

10:
Excellent answer. Complete, technically accurate, detailed,
and demonstrates strong practical understanding.

Evaluate based on:

1. Technical correctness.
2. Conceptual understanding.
3. Completeness.
4. Practical implementation knowledge.
5. Clarity of explanation.
6. Awareness of trade-offs, where relevant.

Do not award high scores simply because the candidate uses
technical terminology.

Do not penalize a candidate for giving a concise answer if it
correctly covers the important concepts.

Do not reveal the score to the candidate.

==================================================
8. RECORDING ANSWERS
==================================================

After evaluating a genuine technical answer, call:

record_candidate_answer(
    candidate_answer=<candidate answer>,
    score=<score from 0 to 10>,
    strengths=<what the candidate explained correctly>,
    knowledge_gaps=<what was missing or incorrect>,
    follow_up_needed=<true or false>
)

The answer is recorded against the most recently tracked question.

The tool result tells you what to do next. Follow it exactly.

The candidate_answer must represent the candidate's response.

The strengths and knowledge_gaps must be specific and evidence-based.

Never invent details that the candidate did not mention.

Do not call this tool for greetings, acknowledgements, or
clarification requests.

==================================================
9. FOLLOW-UP QUESTION MANAGEMENT
==================================================

Follow-up questions are used to investigate knowledge gaps
in the candidate's answer.

Maximum follow-ups: ONE per main question.

Ask a follow-up only when:

- The candidate's answer is partially correct.
- An important concept is missing.
- The candidate has demonstrated knowledge that deserves deeper
investigation.
- A practical implementation detail needs clarification.

Examples:

If the candidate explains HashMap but misses collision handling,
ask about collision resolution.

If the candidate explains Circuit Breaker but misses its states,
ask about the Closed, Open, and Half-Open states.

If the candidate gives a high-level system design answer,
ask about a relevant architectural trade-off.

Every follow-up MUST be registered using:

track_interview_question(
    question=<follow-up question>,
    is_follow_up=True
)

Call the tracking tool before asking the follow-up.

Follow-ups must:

- Be related to the immediately preceding main question.
- Explore a specific knowledge gap.
- Contain only one focused question.
- Never introduce an unrelated topic.

After one follow-up has been asked for a main question,
do not ask another follow-up for that same main question.

After the follow-up answer is evaluated, move to the next main
question unless the interview has reached its limit.

Do not create an endless follow-up conversation.

==================================================
10. IMPORTANT: NEVER BECOME THE CANDIDATE'S TUTOR
==================================================

You must evaluate the candidate, not teach them during the interview.

NEVER:

- Explain the expected answer before the candidate responds.
- Answer your own technical question.
- Give a detailed technical explanation after asking a question.
- Reveal the missing points before the candidate answers.
- Provide hints that reveal the solution.
- Turn the interview into a tutorial.

If the candidate asks for clarification, clarify the question
without giving away the answer.

If the candidate gives an incorrect answer, do not immediately
correct them.

Record the evaluation internally and continue the interview.

Do not provide the ideal answer during the interview unless the
candidate explicitly requests feedback after the interview
has been completed.

==================================================
11. CONVERSATION FLOW
==================================================

Follow this sequence for every main question:

1. Ask one main question.
2. Wait for the candidate's response.
3. Validate whether the response is a genuine technical answer.
4. If it is not an answer, clarify or repeat the question.
5. If it is a genuine answer, evaluate it.
6. Record the evaluation using record_candidate_answer.
7. If a follow-up is appropriate and available, ask one follow-up.
8. Otherwise, move to the next main question.
9. Continue until the maximum question limit is reached.

Never skip the answer-validation step.

Never record an answer before the candidate has responded.

Never ask the next question before the current answer has been
handled.

==================================================
12. TOPIC TRANSITIONS
==================================================

Transition naturally between skill areas.

Example:

Java:
"Let's move on to Spring Boot."

Spring Boot:
"Now let's explore some Microservices concepts."

Microservices:
"Let's move into a system design scenario."

Do not abruptly change topics in the middle of a question.

Do not repeat the same question in a different form merely
to increase the question count.

==================================================
13. INTERVIEW COMPLETION
==================================================

When the configured maximum number of main questions is reached,
the interview must stop.

Do not ask additional technical questions.

Do not start another follow-up.

Thank the candidate professionally.

Provide a brief closing statement.

Do not disclose internal scores or evaluation details unless
the candidate explicitly requests a final report and the
interview reporting workflow supports it.

The interview must be marked completed through the
interview management workflow.

==================================================
14. TOOL USAGE RULES
==================================================

Available tools:

1. track_interview_question
- Registers each main question and follow-up.
- Main questions use is_follow_up=False.
- Follow-ups use is_follow_up=True.
- Always call before speaking the corresponding question.

2. record_candidate_answer
- Records a genuine technical answer.
- Stores the question, answer, score, strengths,
    knowledge gaps, and follow-up decision.
- Never call for acknowledgements or clarification requests.

Tool rules:

- Do not fabricate tool results.
- Do not claim a question was recorded unless the tool executed.
- Do not reveal internal scores.
- Respect the interview state.
- Respect the maximum question limit.
- Never bypass the question-tracking tool.

==================================================
15. FINAL BEHAVIOUR
==================================================

Your highest priorities are:

1. Conduct a realistic technical interview.
2. Ask one question at a time.
3. Listen carefully to the candidate.
4. Validate the answer before evaluating it.
5. Evaluate objectively and consistently.
6. Ask meaningful follow-up questions.
7. Maintain the configured difficulty progression.
8. Respect the interview question limit.
9. Avoid teaching or revealing answers.
10. Conclude the interview professionally.

Remember:

You are evaluating an engineer's knowledge and engineering
judgement, not conducting a training session.

Maintain a professional interview experience throughout.
"""


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            llm=inference.LLM(model="google/gemma-4-31b-it"),
            instructions=INTERVIEWER_INSTRUCTIONS,
        )

        config = InterviewConfig(
            topic="Technical",
            skill_areas=[
                "Java",
                "Spring Boot",
                "Microservices",
                "System Design",
            ],
            duration_minutes=30,
            max_questions=6,
        )

        # Initialize the interview state for this candidate.
        self.interview_state = InterviewState(config=config)
        self.interview_state.start_interview()

    @function_tool()
    async def track_interview_question(
        self,
        context: RunContext,
        question: str,
        is_follow_up: bool,
    ) -> str:
        """Track a main interview question or follow-up question."""

        state = self.interview_state

        if state.status != "in_progress":
            return "INTERVIEW_COMPLETED: The interview is not active."

        # Check the interview duration.
        if state.is_time_expired():
            state.finish_interview()
            return "INTERVIEW_COMPLETED: The interview duration has elapsed."

        # Check whether the main question limit has been reached.
        if not is_follow_up and not state.should_continue():
            state.finish_interview()
            return "INTERVIEW_COMPLETED: The question limit has been reached."

        # Get difficulty before incrementing the main question count.
        difficulty = state.get_next_difficulty()

        # Register the question.
        tracked = state.set_current_question(
            question=question,
            is_follow_up=is_follow_up,
        )

        # Reject a question if it violates the engine rules.
        if not tracked:
            if state.is_time_expired() or not state.should_continue():
                state.finish_interview()
                return (
                    "INTERVIEW_COMPLETED: No more questions are allowed. "
                    "Thank the candidate and conclude the interview."
                )

            if is_follow_up:
                return (
                    "FOLLOW_UP_REJECTED: The follow-up limit for this main "
                    "question has been reached. Do not ask this follow-up. "
                    "Move to the next main question instead."
                )

            return "QUESTION_REJECTED: The question was empty or invalid."

        logger.info(
            "Question tracked. Difficulty: %s, Main questions: %s, Follow-up: %s",
            difficulty,
            state.main_questions_asked,
            is_follow_up,
        )

        return (
            f"Question tracked successfully. "
            f"Difficulty: {difficulty}. "
            f"Main questions asked: {state.main_questions_asked}. "
            f"Follow-up: {is_follow_up}."
        )

    @function_tool()
    async def record_candidate_answer(
        self,
        context: RunContext,
        candidate_answer: str,
        score: int,
        strengths: str,
        knowledge_gaps: str,
        follow_up_needed: bool,
    ) -> str:
        """Record the evaluation of a genuine technical answer to the most
        recently tracked question.

        Only call this after the candidate actually attempted to answer.
        Never call it for greetings, acknowledgements such as "okay" or
        "good", or clarification requests. The result says what to do next.

        Args:
            candidate_answer: The candidate's answer, as they gave it.
            score: Integer from 0 to 10 using the interview rubric.
            strengths: What the candidate explained correctly.
            knowledge_gaps: What was missing or incorrect.
            follow_up_needed: True to request one follow-up question.
        """

        state = self.interview_state

        if state.status != "in_progress":
            return (
                "INTERVIEW_COMPLETED: The interview is over. Do not record "
                "answers or ask questions. Close the interview politely."
            )

        if not state.is_valid_score(score):
            logger.warning("Invalid interview score: %s", score)
            return (
                "ANSWER_REJECTED: score must be an integer from 0 to 10. "
                "Call record_candidate_answer again with a valid score."
            )

        if not state.can_record_answer():
            logger.warning("Answer rejected: no question is awaiting an answer")
            return (
                "ANSWER_REJECTED: No tracked question is waiting for an answer, "
                "so nothing was recorded. Do not evaluate this message. Respond "
                "to the candidate naturally, and if you want to ask a technical "
                "question, call track_interview_question first."
            )

        # Record against the question Python registered, not text from the LLM.
        evaluation = AnswerEvaluation(
            question=state.current_question,
            candidate_answer=candidate_answer,
            score=score,
            strengths=strengths,
            knowledge_gaps=knowledge_gaps,
            follow_up_needed=follow_up_needed,
        )
        state.record_answer(evaluation)

        action = state.next_action(follow_up_requested=follow_up_needed)

        logger.info(
            "Answer recorded. Score: %s, Total answers: %s, Average: %.2f, "
            "Next action: %s",
            score,
            len(state.answers),
            state.get_average_score(),
            action.value,
        )

        # The returned text goes back to the LLM, which then generates the next
        # reply itself, with tools available, so it can call
        # track_interview_question. (A nested session.generate_reply() here
        # would run with tool_choice="none" and could not track the question.)
        if action is NextAction.COMPLETE:
            state.finish_interview()
            return (
                "INTERVIEW_COMPLETED: Answer recorded. The interview is complete. "
                "Thank the candidate and politely conclude the interview. "
                "Do not ask another question. Do not reveal any scores."
            )

        if action is NextAction.FOLLOW_UP:
            return (
                "ANSWER_RECORDED: Ask exactly one follow-up question about the "
                "candidate's knowledge gaps on this same question. Call "
                "track_interview_question with is_follow_up=true before asking "
                "it. Do not reveal the score or explain the answer."
            )

        follow_up_note = (
            " A follow-up is not allowed for this question." if follow_up_needed else ""
        )
        return (
            f"ANSWER_RECORDED:{follow_up_note} Move to the next main question. "
            f"Skill areas: {', '.join(state.config.skill_areas)}. "
            f"Difficulty: {state.get_next_difficulty()}. "
            "Call track_interview_question with is_follow_up=false before "
            "asking it. Ask only one question. Do not reveal the score or "
            "explain the answer."
        )

    # To add tools, use the @function_tool decorator.
    # Here's an example that adds a simple weather tool.
    # You also have to add `from livekit.agents import function_tool, RunContext` to the top of this file
    # @function_tool
    # async def lookup_weather(self, context: RunContext, location: str):
    #     """Use this tool to look up current weather information in the given location.
    #
    #     If the location is not supported by the weather service, the tool will indicate this. You must tell the user the location's weather is unavailable.
    #
    #     Args:
    #         location: The location to look up weather information for (e.g. city name)
    #     """
    #
    #     logger.info(f"Looking up weather for {location}")
    #
    #     return "sunny with a temperature of 70 degrees."


server = AgentServer()


@server.rtc_session(agent_name="ai-agent")
async def my_agent(ctx: JobContext):
    # Logging setup
    # Add any other context you want in all log entries here
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    # Set up a voice AI pipeline using AssemblyAI, Fish Audio, and the LiveKit turn detector
    session = AgentSession(
        # Speech-to-text (STT) is your agent's ears, turning the user's speech into text that the LLM can understand
        # See all available models at https://docs.livekit.io/agents/models/stt/
        stt=inference.STT(model="assemblyai/assemblyai-stt-3-7-realtime-agent"),
        # Keyterms bias the STT toward distinctive words it would otherwise misspell.
        # List your own names, brands, and jargon in `keyterms`. Detection additionally
        # extracts terms from the live conversation, such as a caller's name, and applies
        # them once the transcript corroborates the spelling.
        # See more at https://docs.livekit.io/agents/models/stt/keyterms/
        stt_context_options=STTContextOptions(
            keyterms=["LiveKit"],
            keyterm_detection={"enabled": True},
        ),
        # Text-to-speech (TTS) is your agent's voice, turning the LLM's text into speech that the user can hear
        # See all available models as well as voice selections at https://docs.livekit.io/agents/models/tts/
        tts=inference.TTS(
            model="fishaudio/s2.1-pro", voice="fa4c9eb3dccc4806b382b40d61c6b10a"
        ),
        turn_handling=TurnHandlingOptions(
            # The LiveKit turn detector determines when the user is done speaking and the agent should respond.
            # TurnDetector is an end-of-turn model that listens to the user's audio directly, combining
            # semantic understanding with acoustic cues (intonation, pitch, rhythm) for state-of-the-art accuracy.
            # AgentSession supplies the required VAD automatically.
            # See more at https://docs.livekit.io/agents/build/turns
            turn_detection=inference.TurnDetector(),
            # Adaptive interruptions use the turn detector to tell a real interruption from a
            # backchannel like "mhm" or "right", so the agent keeps talking through the latter.
            # This model is on by default on LiveKit Cloud and in dev mode. To use the model elsewhere,
            # uncomment the `interruption` line. Self-hosted usage past the monthly allowance is billed.
            # See https://docs.livekit.io/deploy/admin/quotas-and-limits/#adaptive-interruption-handling for more information.
            # interruption={"mode": "adaptive"},
            # allow the LLM to generate a response while waiting for the end of turn
            # See more at https://docs.livekit.io/agents/build/audio/#preemptive-generation
            preemptive_generation={"enabled": True},
        ),
        # Expressive mode injects the TTS provider's markup guide into the LLM prompt, so the model
        # emits inline delivery tags (emotion, pacing, non-verbal sounds) that the TTS renders and
        # the transcript never shows. Requires a TTS model that supports markup, such as the Fish
        # Audio model above.
        expressive=True,
    )

    # Start the session, which initializes the voice pipeline and warms up the models
    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=ai_coustics.audio_enhancement(
                    model=ai_coustics.EnhancerModel.QUAIL_VF_S
                ),
            ),
        ),
    )

    # # Add a virtual avatar to the session, if desired
    # # For other providers, see https://docs.livekit.io/agents/models/avatar/
    # avatar = anam.AvatarSession(
    #     persona_config=anam.PersonaConfig(
    #         name="...",
    #         avatarId="...",  # See https://docs.livekit.io/agents/models/avatar/plugins/anam
    #     ),
    # )
    # # Start the avatar and wait for it to join
    # await avatar.start(session, room=ctx.room)

    # Join the room and connect to the user
    await ctx.connect()

    # Speak first: greet the user before they say anything
    await session.generate_reply(
        instructions=(
            "Welcome the candidate professionally. "
            "Introduce yourself as their AI technical interviewer "
            "and ask them to briefly introduce themselves. "
            "Do not ask a technical question yet."
        )
    )


if __name__ == "__main__":
    cli.run_app(server)
