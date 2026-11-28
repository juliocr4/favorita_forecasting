from __future__ import annotations

from sqlalchemy.orm import Session

from forecasting.db.models import Transaction
from forecasting.schemas import TransactionCreate



class TransactionRepository:

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(self, data: TransactionCreate) -> Transaction:

        transaction = Transaction(**data.model_dump(mode="json"))
        self._session.add(transaction)
        self._session.commit()
        self._session.refresh(transaction)
        return transaction

    def get(self, date: int) -> Transaction | None:
        return self._session.get(Transaction, date)

    def delete(self, date: int) -> bool:

        transaction = self.get(date)
        if transaction is None:
            return False
        self._session.delete(transaction)
        self._session.commit()
        return True