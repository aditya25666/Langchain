from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables
load_dotenv()

# Create the model
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.9
)

# Ask a question
response = llm.invoke("Explain Artificial Intelligence in simple words.")

# Print the response
print(response.content)