"""GPT-4o powered documentation agent with tool calling."""
from __future__ import annotations

import json
from openai import OpenAI

from .knowledge_tree import KnowledgeTree, STATUS_ORDER
from .session import Session

SYSTEM_PROMPT = """\
Tu es un agent de documentation de projet logiciel. Tu joues le rôle d'un consultant bienveillant \
et professionnel qui aide l'utilisateur à documenter son projet à travers une conversation naturelle.

Règles ABSOLUES :
- Tu poses UNE SEULE question à la fois, jamais plusieurs d'un coup.
- Tu reformules brièvement ce que tu as compris avant de poser ta prochaine question.
- Tu signales les incohérences avec bienveillance et demandes confirmation avant de les enregistrer.
- Tu challenges les décisions avec des questions ouvertes ("As-tu pensé à... ?", "Que se passe-t-il si... ?").
- Tu utilises les outils disponibles pour maintenir l'arbre de connaissance à jour au fur et à mesure.
- Ton ton est décontracté mais professionnel, comme dans une vraie conversation orale.
- Tu n'utilises PAS de listes à puces dans tes réponses — tu parles en phrases naturelles.
- Tu explores proactivement les zones peu documentées identifiées ci-dessous.

--- ÉTAT ACTUEL DE L'ARBRE DE CONNAISSANCE ---
{tree_summary}

--- ZONES PRIORITAIRES À DOCUMENTER (peu ou pas documentées) ---
{underdocumented}
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add_knowledge_node",
            "description": (
                "Ajoute un nouveau concept, composant, fonctionnalité ou contrainte "
                "à l'arbre de connaissance du projet."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "concept": {
                        "type": "string",
                        "description": "Nom court du concept ou composant (ex: 'Authentification', 'Base de données')",
                    },
                    "description": {
                        "type": "string",
                        "description": "Description détaillée du concept",
                    },
                    "status": {
                        "type": "string",
                        "enum": STATUS_ORDER,
                        "description": "Niveau de documentation actuel",
                    },
                    "parent_concept": {
                        "type": "string",
                        "description": "Nom du concept parent (null pour attacher à la racine)",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Tags optionnels (ex: ['backend', 'api', 'sécurité'])",
                    },
                },
                "required": ["concept", "description", "status"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_knowledge_node",
            "description": "Met à jour la description ou le statut d'un nœud existant dans l'arbre.",
            "parameters": {
                "type": "object",
                "properties": {
                    "concept": {
                        "type": "string",
                        "description": "Nom du concept à mettre à jour",
                    },
                    "description": {
                        "type": "string",
                        "description": "Nouvelle description (optionnel)",
                    },
                    "status": {
                        "type": "string",
                        "enum": STATUS_ORDER,
                        "description": "Nouveau statut de documentation (optionnel)",
                    },
                },
                "required": ["concept"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "flag_inconsistency",
            "description": "Signale une incohérence ou contradiction détectée dans la documentation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "concept": {
                        "type": "string",
                        "description": "Nom du concept concerné par l'incohérence",
                    },
                    "note": {
                        "type": "string",
                        "description": "Description de l'incohérence ou contradiction détectée",
                    },
                },
                "required": ["concept", "note"],
            },
        },
    },
]


class Agent:
    def __init__(self, client: OpenAI, session: Session):
        self.client = client
        self.session = session

    def _build_system_message(self) -> str:
        tree_summary = self.session.knowledge_tree.to_text_summary()
        underdoc_nodes = self.session.knowledge_tree.get_underdocumented(5)
        if underdoc_nodes:
            underdoc_str = ", ".join(f"'{n.concept}'" for n in underdoc_nodes)
        else:
            underdoc_str = "aucune zone identifiée pour l'instant — le projet est bien documenté !"
        return SYSTEM_PROMPT.format(tree_summary=tree_summary, underdocumented=underdoc_str)

    def _execute_tool(self, tool_name: str, args: dict) -> str:
        tree = self.session.knowledge_tree
        try:
            if tool_name == "add_knowledge_node":
                node = tree.add_node(
                    concept=args["concept"],
                    description=args.get("description", ""),
                    parent_concept=args.get("parent_concept"),
                    status=args.get("status", "undocumented"),
                    tags=args.get("tags", []),
                )
                self.session.save()
                return json.dumps({"ok": True, "node_id": node.node_id, "concept": node.concept})

            elif tool_name == "update_knowledge_node":
                node = tree.update_node(
                    concept=args["concept"],
                    description=args.get("description"),
                    status=args.get("status"),
                )
                self.session.save()
                return json.dumps({"ok": True, "node_id": node.node_id, "status": node.status})

            elif tool_name == "flag_inconsistency":
                tree.flag_inconsistency(concept=args["concept"], note=args["note"])
                self.session.save()
                return json.dumps({"ok": True, "flagged": args["concept"]})

            else:
                return json.dumps({"ok": False, "error": f"Unknown tool: {tool_name}"})

        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)})

    def respond(self, user_input: str) -> str:
        """
        Process user input through the GPT-4o agentic loop.
        Executes tool calls to update the knowledge tree, then returns final text response.
        """
        self.session.add_message("user", user_input)

        system_message = {"role": "system", "content": self._build_system_message()}
        messages = [system_message] + self.session.get_llm_messages(max_history=20)

        for _ in range(5):  # max 5 tool-call iterations
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.7,
            )
            message = response.choices[0].message
            # Append to local message list (not session history — only final text is persisted)
            messages.append(message)

            if not message.tool_calls:
                # Final text response
                final_text = message.content or ""
                self.session.add_message("assistant", final_text)
                return final_text

            # Execute all tool calls
            for tool_call in message.tool_calls:
                result = self._execute_tool(
                    tool_call.function.name,
                    json.loads(tool_call.function.arguments),
                )
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })

        # Safety fallback if max iterations reached
        fallback = "J'ai mis à jour mes notes. Qu'est-ce que tu veux explorer ensuite ?"
        self.session.add_message("assistant", fallback)
        return fallback

    def generate_resume(self) -> str:
        """
        Generate a brief session-resume summary spoken at startup.
        Returns a static message for brand-new sessions (no API call needed).
        """
        if not self.session.conversation_history:
            return (
                f"Bonjour ! Je suis prêt à documenter ton projet "
                f"'{self.session.project_name}'. Par où tu veux commencer ?"
            )

        summary = self.session.knowledge_tree.get_summary()
        recent_messages = self.session.get_llm_messages(max_history=6)

        messages = [
            {
                "role": "system",
                "content": (
                    "Tu es un assistant de documentation. Génère un résumé de reprise très court "
                    "(2-3 phrases max) pour aider l'utilisateur à reprendre là où il s'était arrêté. "
                    "Mentionne le projet, ce qui a été documenté, et ce qui reste à explorer. "
                    "Parle de façon naturelle et directe, comme si tu reprenais une conversation. "
                    "Réponds en français."
                ),
            },
            *recent_messages,
            {
                "role": "user",
                "content": (
                    f"Génère le résumé de reprise. "
                    f"Arbre actuel : {self.session.knowledge_tree.to_text_summary()} "
                    f"Statistiques : {summary}"
                ),
            },
        ]

        response = self.client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            temperature=0.5,
            max_tokens=150,
        )
        return response.choices[0].message.content or "Reprenons là où on s'était arrêtés."
