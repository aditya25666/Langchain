from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7
)

parser = JsonOutputParser()

prompt = PromptTemplate(
    template="""
You are an expert MERN Stack Tutor.

Explain the topic: {topic}

Return the response in JSON.

{format_instructions}
""",
    input_variables=["topic"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    }
)

topic = input("Enter MERN Topic: ")

# Format prompt
formatted_prompt = prompt.format(topic=topic)

# Get response from Gemini
response = llm.invoke(formatted_prompt)

# Parse JSON
parsed_response = parser.parse(response.content)

print(parsed_response)