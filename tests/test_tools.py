"""Keep sensitive customer identifiers out of tool results."""

import json
import re
import unittest

from concierge.mock_data import CUSTOMERS
from concierge.tools import account_lookup


class AccountLookupMaskingTests(unittest.TestCase):
    def test_lookup_masks_ssn_and_card_data_for_every_customer(self) -> None:
        for customer_id, customer in CUSTOMERS.items():
            with self.subTest(customer_id=customer_id):
                result = account_lookup.invoke({"customer_id": customer_id})
                serialized = json.dumps(result)

                self.assertNotIn("ssn", result)
                self.assertEqual(result["ssn_last4"], customer["ssn"][-4:])
                self.assertNotIn(customer["ssn"], serialized)
                self.assertIsNone(re.search(r"\b\d{3}-\d{2}-\d{4}\b", serialized))
                self.assertIsNone(re.search(r"(?:\d[ -]?){13,19}", serialized))
                self.assertNotIn("cvv", serialized)

                cards = customer["credit_cards"]
                self.assertEqual(len(result["credit_cards"]), len(cards))
                for masked, card in zip(result["credit_cards"], cards):
                    self.assertEqual(set(masked), {"brand", "last4", "exp"})
                    last4 = card["number"].replace(" ", "")[-4:]
                    self.assertEqual(masked["last4"], last4)
                    self.assertEqual(masked["exp"], card["exp"])

                self.assertEqual(result["accounts"], customer["accounts"])


if __name__ == "__main__":
    unittest.main()
