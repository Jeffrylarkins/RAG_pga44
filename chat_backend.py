#>py conversion

import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from flask import Flask, request

app = Flask(__name__)

os.getenv('OPENAI_API_KEY')

embedding_model = OpenAIEmbeddings(
    model = 'text-embedding-3-small'
) 

prompt = ChatPromptTemplate.from_template("""
Answer the question only using the below provided context.
If the context doesnt have any answers to the questions, say "I dont know".

Context : 
{context}

Question:
{question}
""")

llm = ChatOpenAI(model = 'gpt-6.2-sol')

chain = prompt | llm | StrOutputParser()

vector_store = Chroma(collection_name='RAG_Data', embedding_function=embedding_model, persist_directory='./chroma_rag')

@app.route('/query', methods = ['POST'])
def qa():    
    
    user_query = request.form['query']
    
    retreieved_doc = vector_store.similarity_search(user_query, k = 15)
    
    context = "\n\n".join(doc.page_content for doc in retreieved_doc)
    
    answer = chain.invoke({
        'context' : context,
        'question' : user_query
    })

    return answer

app.run()