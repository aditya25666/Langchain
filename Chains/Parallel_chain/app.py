from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7
)

parser = StrOutputParser()

# ----------------------------
# Step 1 : Generate Notes
# ----------------------------

notes_prompt = PromptTemplate(
    input_variables=["topic"],
    template="Explain {topic} in 5 easy points."
)

notes_chain = notes_prompt | llm | parser

# ----------------------------
# Step 2 : Parallel Tasks
# ----------------------------

quiz_prompt = PromptTemplate(
    input_variables=["notes"],
    template="""
Based on these notes:

{notes}

Generate 5 MCQs.
"""
)

interview_prompt = PromptTemplate(
    input_variables=["notes"],
    template="""
Based on these notes:

{notes}

Generate 5 interview questions.
"""
)

project_prompt = PromptTemplate(
    input_variables=["notes"],
    template="""
Based on these notes:

{notes}

Suggest one beginner project.
"""
)

parallel_chain = RunnableParallel(

    quiz=(
        RunnableLambda(lambda notes: {"notes": notes})
        | quiz_prompt
        | llm
        | parser
    ),

    interview=(
        RunnableLambda(lambda notes: {"notes": notes})
        | interview_prompt
        | llm
        | parser
    ),

    project=(
        RunnableLambda(lambda notes: {"notes": notes})
        | project_prompt
        | llm
        | parser
    )

)

# ----------------------------
# Final Chain
# ----------------------------

final_chain = notes_chain | parallel_chain

response = final_chain.invoke({
    "topic": "React Hooks"
})

print(response)