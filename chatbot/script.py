# from chatbot.src.chat_agent import create_education_agent

# agent = create_education_agent()


# def run_chatbot(question):

#     response = agent.invoke(
#         {
#             "messages": [
#                 {
#                     "role": "user",
#                     "content": question
#                 }
#             ]
#         }
#     )

#     final_msg = response["messages"][-1].content
#     return (final_msg[0]["text"])


from chatbot.src.chat_agent import create_education_agent
from rag.src.memory import Memory

agent = create_education_agent()
memory = Memory()


def run_chatbot(question):

    messages = []

    # Add previous conversations
    for item in memory.messages:
        messages.append(
            {
                "role": "user",
                "content": item["question"]
            }
        )

        messages.append(
            {
                "role": "assistant",
                "content": item["answer"]
            }
        )

    # Add current question
    messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    response = agent.invoke(
        {
            "messages": messages
        }
    )

    final_msg = response["messages"][-1].content
    answer = final_msg[0]["text"]

    # Save current conversation
    memory.add_memory(question, answer)

    return answer