from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7
)

parser = StrOutputParser()

# Prompt 1
notes_prompt = PromptTemplate(
    input_variables=["topic"],
    template="Explain {topic} in 5 points."
)

# Prompt 2
quiz_prompt = PromptTemplate(
    input_variables=["notes"],
    template="""
Based on these notes:

{notes}

Generate 5 MCQs.
"""
)

# Single Chain
chain =  notes_prompt | llm | parser  | quiz_prompt | llm | parser


response = chain.invoke({
    "topic": "React Hooks"
})

print(response)