"""Resolve customer IDs from identifiers representatives have on hand."""

import unittest

from concierge.mock_data import CUSTOMERS
from concierge.tools import TOOLS, find_customer


class FindCustomerTests(unittest.TestCase):
    def test_account_number_resolves_customer_id(self) -> None:
        result = find_customer.invoke({"account_id": "1234"})

        self.assertEqual([match["customer_id"] for match in result], ["CUST-0001"])

    def test_phone_matches_on_digits_regardless_of_formatting(self) -> None:
        customer = CUSTOMERS["CUST-0002"]
        digits = "".join(ch for ch in customer["phone"] if ch.isdigit())
        reformatted = f"{digits[:3]}.{digits[3:6]}.{digits[6:]}"

        result = find_customer.invoke({"phone": reformatted})

        self.assertEqual([match["customer_id"] for match in result], ["CUST-0002"])

    def test_name_match_is_case_insensitive(self) -> None:
        customer = CUSTOMERS["CUST-0003"]

        result = find_customer.invoke({"name": customer["name"].upper()})

        self.assertEqual(
            result,
            [
                {
                    "customer_id": "CUST-0003",
                    "name": customer["name"],
                    "account_ids": [a["account_id"] for a in customer["accounts"]],
                }
            ],
        )

    def test_missing_search_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            find_customer.invoke({})

    def test_results_exclude_sensitive_fields(self) -> None:
        result = find_customer.invoke({"account_id": "1234"})
        serialized = repr(result)
        customer = CUSTOMERS["CUST-0001"]

        self.assertEqual(set(result[0]), {"customer_id", "name", "account_ids"})
        self.assertNotIn(customer["ssn"], serialized)
        for card in customer["credit_cards"]:
            self.assertNotIn(card["number"], serialized)
            self.assertNotIn(card["cvv"], serialized)

    def test_ssn_and_card_number_are_not_search_keys(self) -> None:
        customer = CUSTOMERS["CUST-0001"]
        card_number = customer["credit_cards"][0]["number"]

        with self.assertRaises(ValueError):
            find_customer.invoke({"ssn": customer["ssn"]})
        with self.assertRaises(ValueError):
            find_customer.invoke({"card_number": card_number})
        self.assertEqual(find_customer.invoke({"phone": customer["ssn"]}), [])
        self.assertEqual(find_customer.invoke({"account_id": card_number}), [])

    def test_agent_can_call_find_customer(self) -> None:
        self.assertIn(find_customer, TOOLS)


if __name__ == "__main__":
    unittest.main()
