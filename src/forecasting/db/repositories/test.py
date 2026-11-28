from __future__ import annotations

from sqlalchemy.orm import Session

from forecasting.db.models import Test
from forecasting.schemas import TestCreate



class TestRepository:

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(self, data: TestCreate) -> Test:

        test = Test(**data.model_dump(mode="json"))
        self._session.add(test)
        self._session.commit()
        self._session.refresh(test)
        return test

    def get(self, id: int) -> Test | None:
        return self._session.get(Test, id)

    def delete(self, id: int) -> bool:

        test = self.get(id)
        if test is None:
            return False
        self._session.delete(test)
        self._session.commit()
        return True