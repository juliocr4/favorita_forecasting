from __future__ import annotations

from sqlalchemy.orm import Session

from forecasting.db.models import Oil
from forecasting.schemas import OilCreate
from datetime import date


class OilRepository:

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(self, data: OilCreate) -> Oil:

        oil = Oil(**data.model_dump(mode="json"))
        self._session.add(oil)
        self._session.commit()
        self._session.refresh(oil)
        return oil

    def get(self, date: date) -> Oil | None:
        return self._session.get(Oil, date)

    def delete(self, date: date) -> bool:

        oil = self.get(date)
        if oil is None:
            return False
        self._session.delete(oil)
        self._session.commit()
        return True