from langchain_groq import ChatGroq
from langchain.agents import create_agent
from tools import scrap_web,web_search
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv



load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-120b")

def build_search_agent():
    return create_agent(
        llm,
        tools=[web_search]
    )



def build_scrap_agent():
    return create_agent(
        llm,
        tools=[scrap_web]
    )



writer_template = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional.""")
])

writer_chain = writer_template | llm | StrOutputParser()

critic_template = ChatPromptTemplate.from_messages([
     ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])

critic_chain = critic_template | llm | StrOutputParser()