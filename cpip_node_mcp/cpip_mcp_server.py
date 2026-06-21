import csv
import os

from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from mcp.server.fastmcp import FastMCP

# ============================================================
# Configuration Manager
# ------------------------------------------------------------
# Responsible for loading application configuration from
# environment variables (.env file).
# ============================================================
class ConfigurationManager:
    def __init__(self):
        load_dotenv(override=True)

        self.neo4j_uri = os.getenv("NEO4J_URI")
        self.neo4j_username = os.getenv("NEO4J_USERNAME")
        self.neo4j_password = os.getenv("NEO4J_PASSWORD")

        self.openai_api_key = os.getenv("OPENAI_API_KEY")

        self.embedding_model = "text-embedding-3-small"
        self.llm_model = "gpt-4o-mini"

# ============================================================
# Knowledge Graph Manager
# ------------------------------------------------------------
# Encapsulates all interactions with Neo4j.
# ============================================================
class KnowledgeGraphManager:
    def __init__(self, config: ConfigurationManager):
        self.graph = Neo4jGraph(
            url=config.neo4j_uri,
            username=config.neo4j_username,
            password=config.neo4j_password
        )

    def execute(self, query, params=None):
        return self.graph.query(query, params=params)

    def delete_all_nodes(self):
        self.execute("""
        MATCH (n)
        DETACH DELETE n
        """)

    def create_node(self, node_type, name, description=""):
        query = f"""
        MERGE (n:Entity:{node_type} {{name:$name}})
        SET n.description=$description
        """

        self.execute(query, {"name": name, "description": description})

    def create_relationship(self, parent, child, relation):
        query = f"""
        MATCH (p {{name:$parent}})
        MATCH (c {{name:$child}})
        MERGE (p)-[:{relation}]->(c)
        """
        self.execute(query,{"parent": parent, "child": child})

# ============================================================
# Embedding Manager
# ------------------------------------------------------------
# Responsible for converting text into vectors using
# OpenAI embedding models.
#
# These vectors enable semantic similarity search.
# ============================================================
class EmbeddingManager:
    def __init__(self, config: ConfigurationManager):
        self.embeddings = OpenAIEmbeddings(
            api_key=config.openai_api_key,
            model=config.embedding_model
        )

    def embed_text(self, text):
        return self.embeddings.embed_query(text)

# ============================================================
# CPIP Knowledge Graph Builder
# ------------------------------------------------------------
# Responsible for:
# - Loading nodes from CSV
# - Loading relationships from CSV
# - Generating embeddings
# - Creating vector indexes
# ============================================================
class CpipKnowledgeGraphBuilder:
    def __init__(
        self,
        kg: KnowledgeGraphManager,
        embedding_manager: EmbeddingManager
    ):
        self.kg = kg
        self.embedding_manager = embedding_manager

    def create_nodes(self, file_name):
        with open(file_name, "r") as file:
            reader = csv.DictReader(file)
            for row in reader:
                self.kg.create_node(row["Type"],row["Name"],row["Description"])

    def create_relationships(self, file_name):
        with open(file_name, "r") as file:
            reader = csv.DictReader(file)
            for row in reader:
                self.kg.create_relationship(row["Primary Node"],row["Secondary Node"],row["Relation Type"])

    def generate_embeddings(self):
        nodes = self.kg.execute("""
        MATCH (n:Entity)
        RETURN
            elementId(n) AS nodeId,
            labels(n) AS labels,
            n.name AS name,
            n.description AS description
        """)

        for node in nodes:
            text = f"""
            Type: {node['labels'][1]}
            Name: {node['name']}
            Description: {node['description']}
            """

            embedding = self.embedding_manager.embed_text(text)

            self.kg.execute("""
            MATCH (n)
            WHERE elementId(n)=$nodeId
            SET n.embedding=$embedding
            """,
            {
                "nodeId": node["nodeId"],
                "embedding": embedding
            })

    def create_vector_index(self):
        self.kg.execute("""
        DROP INDEX cpip_vector_index IF EXISTS
        """)

        self.kg.execute("""
        CREATE VECTOR INDEX cpip_vector_index IF NOT EXISTS
        FOR (n:Entity)
        ON (n.embedding)
        OPTIONS {
            indexConfig: {
                `vector.dimensions`: 1536,
                `vector.similarity_function`: 'cosine'
            }
        }
        """)

    def build(self, node_csv, relation_csv):
        self.create_nodes(node_csv)
        self.create_relationships(relation_csv)
        self.generate_embeddings()
        self.create_vector_index()

# ============================================================
# CPIP GraphRAG Assistant
# ------------------------------------------------------------
# Implements Retrieval-Augmented Generation using:
#
# 1. Semantic Search
#    Find the most relevant graph node.
#
# 2. Graph Traversal
#    Retrieve connected graph context.
#
# 3. LLM Generation
#    Generate answer using graph context.
#
# This is the core GraphRAG workflow.
# ============================================================
class CpipRagAssistant:
    def __init__(
        self,
        config: ConfigurationManager,
        kg: KnowledgeGraphManager,
        embedding_manager: EmbeddingManager
    ):
        self.kg = kg
        self.embedding_manager = embedding_manager
        self.chat = ChatOpenAI(
            api_key=config.openai_api_key,
            model=config.llm_model,
            temperature=0
        )

    def vector_search(self, question):
        vector = self.embedding_manager.embed_text(question)
        
        result = self.kg.execute("""
        CALL db.index.vector.queryNodes(
            'cpip_vector_index',
            5,
            $embedding
        )
        YIELD node, score

        RETURN
            node.name AS name,
            labels(node) AS labels,
            node.description AS description,
            score
        """,
        {
            "embedding": vector
        })
        
        return result

    def get_graph_context(self, node_name):
        result = self.kg.execute("""
        MATCH (n {name:$name})-[r*1..2]->(m)

        RETURN
            labels(n) AS nodeType,
            n.name AS node,
            [rel IN r | type(rel)] AS relations,
            m.name AS associatedNode
        """,
        {
            "name": node_name
        })
        
        return result

    def ask(self, question):
        context = ""
        results = self.vector_search(question)
        if results:
            matched_node = results[0]["name"]
            graph_context = self.get_graph_context(matched_node)
            context = "\n".join(
                str(row)
                for row in graph_context
            )

        prompt = f"""
        You are a CPIP (Control Plan Inspection Plan) expert.
        Refer below graph context to answer the question related 
        to CPIP (Control Plan Inspection Plan).
        Kindly provide point to point answers using provided knowledge graph context.

        Context:
        {context}

        Question:
        {question}
        """

        response = self.chat.invoke(prompt)
        return response.content

# ============================================================
# Application Initialization
# ------------------------------------------------------------
# Initialize all required components:
# ============================================================
config = ConfigurationManager()
kg = KnowledgeGraphManager(config)
embeddings = EmbeddingManager(config)
builder = CpipKnowledgeGraphBuilder(kg, embeddings)
assistant = CpipRagAssistant(config, kg, embeddings)

# kg.delete_all_nodes()
# builder.build("./cpip_nodes.csv", "./cpip_nodes_relations.csv")


# ============================================================
# MCP Server Initialization
# ------------------------------------------------------------
# Create an MCP server and define a tool that allows asking 
# questions to the CPIP moderator.
# ============================================================
mcp = FastMCP('AskCpipModerator')  

# ============================================================
# MCP Tool: Ask CPIP Moderator
# ------------------------------------------------------------
# This tool acts as an intelligent CPIP assistant powered by:
#
# 1. Semantic Search (Vector Search)
#    - Finds the most relevant CPIP node.
#
# 2. Graph Retrieval
#    - Retrieves connected entities and relationships.
#
# 3. LLM Generation
#    - Uses graph context to generate an answer.
#
# Supported Topics:
# - Control Plans
# - Operations
# - Inspection Definitions
# - Control Methods
# - Characteristics
#
# Example Questions:
# - Which could be the potential Operations of 'Car Air filtration System' Control Plan?
# - What are the Inspection Definitions of a 'Elbow processing' Operation?
# - What are the Inspection Definitions of a 'Rubber valve processing' Operation?
# ============================================================
@mcp.tool()
def ask_cpip_moderator(question: str ) -> str:
    """
    Ask the question to CPIP Moderator.

    Args:
        question (str):
            User question related to CPIP concepts like
            Control Plans, Operations, Inspection Definitions, Control Methods,
            Characteristics etc.

    Returns:
        str:
            Answer generated using Knowledge Graph
            retrieval and Large Language Model reasoning.
    """

    answer = assistant.ask(question)

    print(f"Question to CPIP Moderator : {question}")
    print(f"Answer from CPIP Moderator: {answer}")

    return answer

# ============================================================
# Application Entry Point
# ------------------------------------------------------------
# Build the Knowledge Graph and execute GraphRAG queries.
# ============================================================
if __name__ == "__main__":
    mcp.run('sse')
    