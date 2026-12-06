from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

model   = OllamaLLM(model="llama3.2")

template = """
you are an expert in answering questions about pizza restaurants.
here are some relevant review: {reviews} about pizza restaurants:
Here is the question to answer : {question}
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

result = chain.invoke({
    "reviews": "The pizza was amazing! The crust was perfect and the toppings were fresh. The service was also great",
    "question": "What is the overall impression of the pizza restaurant based on the reviews?" 
      })

print(result)

