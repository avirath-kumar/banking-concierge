"""Exercise the compiled graph's tool loop without provider calls."""

import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage

from concierge.graph import graph


class GraphToolLoopTests(unittest.TestCase):
    def test_retrieval_result_returns_to_agent_and_increments_counter(self) -> None:
        expected_answer = "The retrieved document describes a monthly fee."
        model = Mock()
        model.invoke.side_effect = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_banking_docs",
                        "args": {"query": "Everyday Checking fee"},
                        "id": "retrieval-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content=expected_answer),
        ]
        documents = [
            Document(
                page_content="Everyday Checking has a monthly fee.",
                metadata={"source": "checking_accounts.md"},
            )
        ]

        with patch("concierge.graph._make_model", return_value=model):
            with patch("concierge.tools.retrieve", return_value=documents) as retrieve:
                result = graph.invoke(
                    {"messages": [{"role": "user", "content": "What is the fee?"}]}
                )

        retrieve.assert_called_once_with("Everyday Checking fee", k=4)
        self.assertEqual(result["retrieval_calls"], 1)
        self.assertIsInstance(result["messages"][2], ToolMessage)
        self.assertIn("[source: checking_accounts.md]", result["messages"][2].content)
        second_prompt = model.invoke.call_args_list[1].args[0]
        self.assertIsInstance(second_prompt[-1], ToolMessage)
        self.assertEqual(result["messages"][-1].content, expected_answer)

    def test_account_number_resolves_customer_before_account_lookup(self) -> None:
        model = Mock()
        model.invoke.side_effect = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "find_customer",
                        "args": {"account_id": "1234"},
                        "id": "find-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "account_lookup",
                        "args": {"customer_id": "CUST-0001"},
                        "id": "lookup-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Here is the balance."),
        ]

        with patch("concierge.graph._make_model", return_value=model):
            result = graph.invoke(
                {"messages": [{"role": "user", "content": "Balance on account 1234?"}]}
            )

        find_result, lookup_result = result["messages"][2], result["messages"][4]
        self.assertEqual(find_result.status, "success")
        self.assertIn("CUST-0001", find_result.content)
        self.assertEqual(lookup_result.status, "success")
        self.assertIn("1234", lookup_result.content)


if __name__ == "__main__":
    unittest.main()
