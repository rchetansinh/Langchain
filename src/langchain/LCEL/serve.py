from fastapi import FastAPI
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
import openai
import os
from langserve import add_routes
from dotenv import load_dotenv
load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
openai.api_key=os.getenv("OPENAI_API_KEY")


model=ChatGroq(
    model="openai/gpt-oss-20b",groq_api_key=groq_api_key
)

# 1 . Create prompt template

system_templete = "Traslate the following into {language}"

prompt = ChatPromptTemplate([
    ("system",system_templete),
    ("user","{text}")
])

parser = StrOutputParser()

##create chain

chain = prompt | model | parser


### App defination
app = FastAPI(
    title="This is my Lanchain server",
    version="1.0",
    description="A Simple API server using Langchain runnable interdaces"
    )

#adding chain route
add_routes(
    app,
    chain,
    path="/chain"
)


if __name__ =="__main__":
    import uvicorn
    uvicorn.run(app,host="127.0.0.1",port=8000)
