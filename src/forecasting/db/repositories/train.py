from __future__ import annotations

from sqlalchemy.orm import Session

from forecasting.db.models import Train
from forecasting.schemas import TrainCreate



class TrainRepository:

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(self, data: TrainCreate) -> Train:

        train = Train(**data.model_dump(mode="json"))
        self._session.add(train)
        self._session.commit()
        self._session.refresh(train)
        return train

    def get(self, id: int) -> Train | None:
        return self._session.get(Train, id)

    def delete(self, id: int) -> bool:

        train = self.get(id)
        if train is None:
            return False
        self._session.delete(train)
        self._session.commit()
        return True