from __future__ import annotations

from sqlalchemy.orm import Session

from forecasting.db.models import Store
from forecasting.schemas import StoreCreate



class StoreRepository:

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(self, data: StoreCreate) -> Store:

        store = Store(**data.model_dump(mode="json"))
        self._session.add(store)
        self._session.commit()
        self._session.refresh(store)
        return store

    def get(self, store_nbr: int) -> Store | None:
        return self._session.get(Store, store_nbr)

    def delete(self, store_nbr: int) -> bool:

        store = self.get(store_nbr)
        if store is None:
            return False
        self._session.delete(store)
        self._session.commit()
        return True