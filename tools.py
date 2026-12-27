from langchain_core.tools import tool
import os
from dotenv import load_dotenv
from langchain_tavily import TavilySearch
import requests
from bs4 import BeautifulSoup
from rich import print



load_dotenv()

search = TavilySearch(max_results=2, topic="news", time_range="week")



@tool
def web_search(topic:str)->str:
    """search the web for recent and reliable information on a topic. Return url, titles and snippets"""
    response =  search.invoke({"query" : topic})
    print("Debug : ", {"query" : topic})

    results = response.get("results",[])
    formatted_news = ''
    for i,article in enumerate(results,1):
            formatted_news += f"{i}. " +  f"title : {article['title']}\n" + f"url : {article['url']}\n\n"
    
    return formatted_news



@tool
def scrap_web(url:str)->str:
    """Scrap and return the text content for a given url for deeper reading"""
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        res = soup.get_text(separator=" ", strip=True)[:3000]
        print("Debug : ", {f"scrap - {url}" : res})
        return res
    except Exception as e:
        return f"Could not scrape URL: {str(e)}"

