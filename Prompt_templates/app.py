from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

# Load API key
load_dotenv()

# Create Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7
)

# Create Prompt Template
prompt = PromptTemplate(
    input_variables=["topic", "level"],
    template="""
You are an expert MERN Stack tutor.

Explain {topic} for a {level} learner in 10 lines.

Include:
- Simple explanation
- One real-world analogy
- One code example
- One practice question
"""
)

# User Input
topic = input("Enter MERN Topic: ")
level = input("Enter Level (Beginner/Intermediate/Advanced): ")

# Create final prompt
final_prompt = prompt.format(
    topic=topic,
    level=level
)

# Get response
response = llm.invoke(final_prompt)

print("\n🤖 MERN Tutor\n")
print(response.content)