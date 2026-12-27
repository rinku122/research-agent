from agent import build_scrap_agent , build_search_agent , writer_chain , critic_chain
from rich import print




def run_research_pipeline(inputTopic:str)->dict:
    state = {}

    #step 1
    print("--------Searching Web --------")
    search_engine = build_search_agent();
    search_results = search_engine.invoke({"messages" : {"role" :"user","content": inputTopic}})
    state['search_results'] = search_results['messages'][-1].content[:-800]
    print("-------Search Results-------------")
    print(state['search_results'])

    #step 2
    print("--------Searching Web --------")
    scrap_engine = build_scrap_agent()
    scrap_results = scrap_engine.invoke({
        "messages" : {
            "role" : "user" ,"content" : f"Giving you some search results, that are curated, but we need more deeper analysis , so you can choose top 3 urls from search result given to you and scrap those and return the results with there urls in  a good  readable format.But keep in mind scrap ATMOST 2, choosing any 2 urls\n {state['search_results']}"
        }
    })

    state['scrap_results'] = scrap_results['messages'][-1].content
    print("-------Scrap Results-------------")
    print(state['scrap_results'])

    research_combined = (
      f"SEARCH_RESULT : \n{state['search_results'][:-2500]}\n\n"
      f"DETAILED SCRAPED CONTENT : \n{state['scrap_results'][:-3000]}\n\n"
    )   
    print("-------Combined Input for Report --------")
    print(research_combined)

    #step 3
    print("-------Generating Report --------")
    state['report'] = writer_chain.invoke({"topic" : inputTopic,"research" : research_combined })
    print("-------Report-------------")
    print(state['report'])

    #step 4
    print("-------Critic  Comments --------")
    state['comments'] = critic_chain.invoke({"report" : state['report']})
    print(state['comments'])


    
    # Result
    print("-------Result--------")
    print(state)





# topic = input(f"Give a topic for research : ")    
run_research_pipeline("Search a topic and keep the URLs in the final response, that is very important - Effect of AI on software engineering")
