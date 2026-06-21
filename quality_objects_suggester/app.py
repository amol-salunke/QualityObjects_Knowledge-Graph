from typing import TypedDict
import gradio as gr
from langgraph.graph import StateGraph, END
from llama_index.llms.ollama import Ollama
from llama_index.tools.mcp import BasicMCPClient, McpToolSpec
from llama_index.core.agent import ReActAgent

# ============================================================
# Workflow State
# ============================================================
class GraphState(TypedDict):
    question: str
    is_valid: bool
    answer: str


# ============================================================
# Configuration Manager
# ============================================================
class ConfigurationManager:
    MCP_SERVERS = ["http://127.0.0.1:8000/sse"]
    MODEL_NAME = "qwen2.5:7b"
    REQUEST_TIMEOUT = 180.0
    TEMPERATURE = 0

    SYSTEM_PROMPT = """
    You are an expert FMEA and CPIP Moderator.

    You help users with:
    - FMEA Root Nodes
    - System Elements
    - Function Elements
    - Failure Modes
    - Failure Causes
    - Failure Effects
    - Characteristics
    - Control Plans
    - Operations
    - Inspection Definitions
    - Control Methods

    Provide:
    - Clear answers
    - Accurate information
    - Concise explanations
    """

    VALIDATION_PROMPT = """
    Determine whether the following question is related to
    FMEA or CPIP concepts.

    Supported Topics:
    - FMEA Root Nodes
    - System Elements
    - Function Elements
    - Failure Modes
    - Failure Causes
    - Failure Effects
    - Characteristics
    - Control Plans
    - Operations
    - Inspection Definitions
    - Control Methods

    IMPORTANT:
    Reply with ONLY one word:
    Yes
    or
    No

    Question:
    {question}
    """


# ============================================================
# LLM Manager
# ============================================================
class LlmManager:
    def __init__(self, config: ConfigurationManager):
        self.llm = Ollama(
            model=config.MODEL_NAME,
            request_timeout=config.REQUEST_TIMEOUT,
            temperature=config.TEMPERATURE
        )


# ============================================================
# MCP Tool Manager
# ============================================================
class McpToolManager:
    def __init__(self, config: ConfigurationManager):
        self.clients = [BasicMCPClient(url) for url in config.MCP_SERVERS]
        self.tool_specs = [McpToolSpec(client=client) for client in self.clients]

    async def get_tools(self):
        all_tools = []
        for tool_spec in self.tool_specs:
            tools = await tool_spec.to_tool_list_async()
            all_tools.extend(tools)

        return all_tools


# ============================================================
# Question Validator
# ============================================================
class QuestionValidator:
    def __init__(
        self,
        config: ConfigurationManager,
        llm_manager: LlmManager
    ):
        self.config = config
        self.llm = llm_manager.llm

    def validate(self,question: str) -> bool:
        prompt = self.config.VALIDATION_PROMPT.format(question=question)
        response = self.llm.complete(prompt)
        result = str(response).strip().upper()
        return "YES" in result


# ============================================================
# FMEA / CPIP Agent
# ============================================================
class FmeaCpipAgent:
    def __init__(
        self,
        config: ConfigurationManager,
        llm_manager: LlmManager,
        mcp_tool_manager: McpToolManager
    ):
        self.config = config
        self.llm = llm_manager.llm
        self.mcp_tool_manager = mcp_tool_manager

    async def ask(self,question: str) -> str:
        try:

            tools = await self.mcp_tool_manager.get_tools()
            agent = ReActAgent.from_tools(
                tools=tools,
                llm=self.llm,
                verbose=True,
                system_prompt=self.config.SYSTEM_PROMPT
            )
            response = agent.chat(question)
            return response.response.strip()

        except Exception as ex:
            return f"Error while processing request: {str(ex)}"


# ============================================================
# Workflow Manager
# ============================================================
class WorkflowManager:
    def __init__(
        self,
        validator: QuestionValidator,
        agent: FmeaCpipAgent
    ):
        self.validator = validator
        self.agent = agent
        self.app = self._build_graph()

    def validate_question(self,state: GraphState):
        state["is_valid"] = self.validator.validate(state["question"])
        return state

    def route_question(self,state: GraphState):
        if state["is_valid"]:
            return "valid"
        return "invalid"

    async def valid_question(self, state: GraphState):
        state["answer"] = await self.agent.ask(state["question"])
        return state

    def invalid_question(
        self,
        state: GraphState
    ):
        state["answer"] = "I can assist only with FMEA and CPIP-related topics, Please ask an FMEA or CPIP-related question."
        return state

    def _build_graph(self):
        graph = StateGraph(GraphState)

        graph.add_node("validate_question", self.validate_question)
        graph.add_node("valid_question",self.valid_question)
        graph.add_node("invalid_question",self.invalid_question)

        graph.set_entry_point("validate_question")
        graph.add_conditional_edges("validate_question",self.route_question,
            {
                "valid": "valid_question",
                "invalid": "invalid_question"
            }
        )
        graph.add_edge("valid_question",END)
        graph.add_edge("invalid_question",END)

        return graph.compile()

    async def ask(self,question: str):
        return await self.app.ainvoke({"question": question})


# ============================================================
# UI Manager
# ============================================================
class UiManager:
    def __init__(
        self,
        workflow_manager: WorkflowManager
    ):
        self.workflow_manager = workflow_manager

    async def get_answer(self,question: str):
        response = await self.workflow_manager.ask(question)

        print("\n==============================")
        print("Question:")
        print(question)

        print("\nAnswer:")
        print(response["answer"])
        print("==============================\n")

        return response["answer"]

    def launch(self):
        interface = gr.Interface(
            fn=self.get_answer,
            inputs=gr.Textbox(
                lines=3,
                label="Question:",
                placeholder="Ask your FMEA or CPIP related question..."
            ),
            outputs=gr.Textbox(
                lines=12,
                label="Moderator Response:"
            ),
            title="FMEA & CPIP AI Moderator",
            description=""
        )

        interface.launch()


# ============================================================
# Application Bootstrap
# ============================================================
class Application:
    def __init__(self):
        config = ConfigurationManager()
       
        llm_manager = LlmManager(config)
        mcp_tool_manager = McpToolManager(config)
        validator = QuestionValidator(config, llm_manager)
       
        agent = FmeaCpipAgent(config, llm_manager, mcp_tool_manager)
        workflow = WorkflowManager(validator, agent)
        self.ui = UiManager(workflow)

    def run(self):
        self.ui.launch()


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    app = Application()
    app.run()
    
    
    