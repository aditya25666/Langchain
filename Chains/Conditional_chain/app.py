from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7
)

parser = StrOutputParser()

# MERN Prompt
mern_prompt = PromptTemplate(
    input_variables=["topic"],
    template="You are a MERN tutor. Explain {topic}."
)

# Java Prompt
java_prompt = PromptTemplate(
    input_variables=["topic"],
    template="You are a Java tutor. Explain {topic}."
)

# Python Prompt (Default)
python_prompt = PromptTemplate(
    input_variables=["topic"],
    template="You are a Python tutor. Explain {topic}."
)

# Create Chains
mern_chain = mern_prompt | llm | parser
java_chain = java_prompt | llm | parser
python_chain = python_prompt | llm | parser

# Conditional Chain
branch_chain = RunnableBranch(

    (
        lambda x: x["subject"].lower() == "mern",
        mern_chain
    ),

    (
        lambda x: x["subject"].lower() == "java",
        java_chain
    ),

    # Default Chain
    python_chain
)

subject = input("Enter Subject (mern/java/python): ")
topic = input("Enter Topic: ")

response = branch_chain.invoke({
    "subject": subject,
    "topic": topic
})

print("\n========== OUTPUT ==========\n")
print(response)