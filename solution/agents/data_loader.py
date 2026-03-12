"""Agent 1 -- DataLoaderAgent

Loads all 5 data sources and builds a unified DataBundle with linkage maps
connecting users to their transactions, locations, emails, and SMS.
"""
from __future__ import annotations
import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TransactionRecord:
    """One row from transactions.csv."""
    transaction_id: str
    sender_id: str
    recipient_id: str
    transaction_type: str
    amount: float
    location: str
    payment_method: str
    sender_iban: str
    recipient_iban: str
    balance_after: float
    description: str
    timestamp: str


@dataclass
class UserProfile:
    """One entry from users.json."""
    first_name: str
    last_name: str
    birth_year: int
    salary: float
    job: str
    iban: str
    city: str
    lat: float
    lng: float
    description: str
    full_name: str = ""

    def __post_init__(self):
        self.full_name = f"{self.first_name} {self.last_name}"


@dataclass
class LocationRecord:
    """One entry from locations.json."""
    biotag: str
    timestamp: str
    lat: float
    lng: float
    city: str


@dataclass
class DataBundle:
    """Container passed through the entire pipeline."""
    transactions: list[TransactionRecord]
    transaction_ids: list[str]
    users: list[UserProfile]
    locations: dict[str, list[LocationRecord]]   # biotag -> records
    emails: dict[str, list[str]]                  # user full_name -> raw mail strings
    sms: dict[str, list[str]]                     # user full_name -> raw sms strings
    user_by_iban: dict[str, UserProfile]
    user_by_biotag: dict[str, UserProfile]


class DataLoaderAgent:
    """Loads and normalizes all dataset files into a DataBundle."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir

    def run(self) -> DataBundle:
        users = self._load_users()
        user_by_iban = {u.iban: u for u in users}
        transactions = self._load_transactions()
        transaction_ids = [t.transaction_id for t in transactions]
        locations = self._load_locations()
        emails = self._load_emails(users)
        sms = self._load_sms(users)

        # Build biotag -> user map from transaction IBAN co-occurrence
        user_by_biotag = self._build_biotag_map(transactions, user_by_iban)

        return DataBundle(
            transactions=transactions,
            transaction_ids=transaction_ids,
            users=users,
            locations=locations,
            emails=emails,
            sms=sms,
            user_by_iban=user_by_iban,
            user_by_biotag=user_by_biotag,
        )

    # -- Loaders -----------------------------------------------------------

    def _load_transactions(self) -> list[TransactionRecord]:
        path = self.data_dir / "transactions.csv"
        records = []
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                records.append(TransactionRecord(
                    transaction_id=row["transaction_id"],
                    sender_id=row["sender_id"],
                    recipient_id=row["recipient_id"],
                    transaction_type=row["transaction_type"],
                    amount=float(row["amount"]) if row.get("amount") else 0.0,
                    location=row.get("location", ""),
                    payment_method=row.get("payment_method", ""),
                    sender_iban=row.get("sender_iban", ""),
                    recipient_iban=row.get("recipient_iban", ""),
                    balance_after=float(row["balance_after"]) if row.get("balance_after") else 0.0,
                    description=row.get("description", ""),
                    timestamp=row.get("timestamp", ""),
                ))
        return records

    def _load_users(self) -> list[UserProfile]:
        path = self.data_dir / "users.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        users = []
        for u in raw:
            res = u.get("residence", {})
            users.append(UserProfile(
                first_name=u["first_name"],
                last_name=u["last_name"],
                birth_year=u.get("birth_year", 0),
                salary=float(u.get("salary", 0)),
                job=u.get("job", ""),
                iban=u.get("iban", ""),
                city=res.get("city", ""),
                lat=float(res.get("lat", 0)),
                lng=float(res.get("lng", 0)),
                description=u.get("description", ""),
            ))
        return users

    def _load_locations(self) -> dict[str, list[LocationRecord]]:
        path = self.data_dir / "locations.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        grouped: dict[str, list[LocationRecord]] = {}
        for loc in raw:
            rec = LocationRecord(
                biotag=loc["biotag"],
                timestamp=loc.get("timestamp", ""),
                lat=float(loc.get("lat", 0)),
                lng=float(loc.get("lng", 0)),
                city=loc.get("city", ""),
            )
            grouped.setdefault(rec.biotag, []).append(rec)
        return grouped

    def _load_emails(self, users: list[UserProfile]) -> dict[str, list[str]]:
        """Load emails and group by user full name via To: header."""
        path = self.data_dir / "mails.json"
        raw = json.loads(path.read_text(encoding="utf-8"))

        name_lookup: dict[str, str] = {}
        for u in users:
            name_lookup[f"{u.first_name} {u.last_name}".lower()] = u.full_name

        grouped: dict[str, list[str]] = {}
        for entry in raw:
            mail_text = entry.get("mail", "")
            to_match = re.search(r'To:\s*"?([^"<\n]+)"?\s*<', mail_text)
            if to_match:
                recipient_name = to_match.group(1).strip().lower()
                user_key = name_lookup.get(recipient_name)
                if user_key:
                    grouped.setdefault(user_key, []).append(mail_text)
        return grouped

    def _load_sms(self, users: list[UserProfile]) -> dict[str, list[str]]:
        """Load SMS and group by user full name via first-name greeting."""
        path = self.data_dir / "sms.json"
        raw = json.loads(path.read_text(encoding="utf-8"))

        first_name_lookup: dict[str, str] = {}
        for u in users:
            first_name_lookup[u.first_name.lower()] = u.full_name

        grouped: dict[str, list[str]] = {}
        for entry in raw:
            sms_text = entry.get("sms", "")
            greet_match = re.search(r'(?:Hi|Dear|Hello|Hey)\s+(\w+)', sms_text)
            if greet_match:
                first = greet_match.group(1).strip().lower()
                user_key = first_name_lookup.get(first)
                if user_key:
                    grouped.setdefault(user_key, []).append(sms_text)
        return grouped

    def _build_biotag_map(
        self,
        transactions: list[TransactionRecord],
        user_by_iban: dict[str, UserProfile],
    ) -> dict[str, UserProfile]:
        """Build biotag -> UserProfile by matching biotag IDs to IBANs in transactions.

        When a transaction has sender_id as a biotag and sender_iban links to a user,
        we map that biotag to that user (same for recipient side).
        """
        biotag_map: dict[str, UserProfile] = {}
        biotag_re = re.compile(r'^[A-Z\u00C0-\u024F]{4}-[A-Z\u00C0-\u024F]{4}-\w{2,3}-[A-Z]{3}-\d$')

        for txn in transactions:
            if biotag_re.match(txn.sender_id) and txn.sender_iban:
                user = user_by_iban.get(txn.sender_iban)
                if user and txn.sender_id not in biotag_map:
                    biotag_map[txn.sender_id] = user

            if biotag_re.match(txn.recipient_id) and txn.recipient_iban:
                user = user_by_iban.get(txn.recipient_iban)
                if user and txn.recipient_id not in biotag_map:
                    biotag_map[txn.recipient_id] = user

        return biotag_map
