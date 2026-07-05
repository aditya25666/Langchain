from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load API Key
load_dotenv()

# Create LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7
)

# Create Prompt Template
prompt = PromptTemplate(
    input_variables=["topic"],
    template="Explain {topic} in simple words."
)

# Create Output Parser
parser = StrOutputParser()  ## Using string output parser ##

# Create Chain
chain = prompt | llm | parser

# User Input
topic = input("Enter Topic: ")

# Invoke Chain
response = chain.invoke({
    "topic": topic
})

# Print Response
print(response)