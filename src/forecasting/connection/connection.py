from __future__ import annotations

import logging
from types import TracebackType

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from forecasting.configuration import get_db_auth, DBAuth

logger = logging.getLogger(__name__)


class DatabaseConnection:
    """
    Manage the SQLAlchemy engine and session lifecycle for the app.

    Wraps engine creation, session factory configuration and disposal behind
    a small interface. It can be used as a context manager (recommended) or
    by calling :meth:`connect` and :meth:`disconnect` explicitly.

    Parameters
    ----------
    config : DBSettings, optional
        Database settings (user, password, host, name). Defaults to the
        module-level ``db_settings`` instance.

    Attributes
    ----------
    url : str
        SQLAlchemy connection URL built from ``config``. Read-only.

    See Also
    --------
    sqlalchemy.engine.create_engine : Engine factory used internally.
    sqlalchemy.orm.sessionmaker : Session factory used internally.

    Notes
    -----
    The engine is created with ``pool_pre_ping=True`` so stale pooled
    connections are detected and replaced transparently. Sessions are
    created with ``expire_on_commit=False``, so ORM instances remain usable
    after a commit without triggering a refresh.

    The caller owns the sessions returned by :meth:`session` and is
    responsible for closing them.

    Examples
    --------
    # >>> with DatabaseConnection(db_settings) as db:
    # ...     db.ping()
    # ...     with db.session() as session:
    # ...         repo = LocationRepository(session)
    # True
    """

    def __init__(self, config: DBAuth = None) -> None:
        self._config = config if config else get_db_auth()
        self._engine: Engine | None = None
        self._session_factory: sessionmaker[Session] | None = None

    @property
    def url(self) -> str:
        """
        Build the PostgreSQL connection URL.

        Returns
        -------
        str
            URL using the ``postgresql+psycopg`` driver, in the form
            ``postgresql+psycopg://user:password@host/name``.

        Warnings
        --------
        The returned string contains the database password in clear text.
        Do not log or display it.
        """

        return (
            f"postgresql+psycopg://{self._config.user}:"
            f"{self._config.password}@{self._config.host}/"
            f"{self._config.name}"
        )

    def connect(self) -> None:
        """
        Create the engine and session factory.

        Calling this method when the engine already exists is a no-op, so
        it is safe to call more than once.

        Returns
        -------
        None
        """

        if self._engine is not None:
            return
        self._engine = create_engine(self.url, pool_pre_ping=True, connect_args={"options": "-csearch_path=scraping,public"})
        self._session_factory = sessionmaker(bind=self._engine, expire_on_commit=False)
        logger.info("Database engine created for host=%s db=%s", self._config.host, self._config.name)

    def disconnect(self) -> None:
        """
        Dispose of the engine and release pooled connections.

        Resets the internal engine and session factory, so :meth:`session`
        and :meth:`ping` will raise until :meth:`connect` is called again.
        Safe to call when not connected.

        Returns
        -------
        None
        """

        if self._engine is not None:
            self._engine.dispose()
            logger.info("Database engine disposed")
        self._engine = None
        self._session_factory = None

    def session(self) -> Session:
        """
        Create a new database session.

        Returns
        -------
        sqlalchemy.orm.Session
            A new session bound to the engine. It can be used as a context
            manager, which closes it on exit. Note that it does not commit
            automatically.

        Raises
        ------
        RuntimeError
            If the connection has not been established.
        """

        if self._session_factory is None:
            raise RuntimeError("DatabaseConnection is not connected. Use it as a context manager or call connect().")
        return self._session_factory()

    def ping(self) -> bool:
        """
        Verify that the database connection is alive.

        Runs a trivial ``SELECT 1`` query. Failures are logged with their
        traceback.

        Returns
        -------
        bool
            ``True`` if the query succeeds, ``False`` if a database error
            occurs.

        Raises
        ------
        RuntimeError
            If the connection has not been established.
        """

        if self._engine is None:
            raise RuntimeError("DatabaseConnection is not connected.")
        try:
            with self._engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except SQLAlchemyError:
            logger.exception("Database ping failed")
            return False

    def __enter__(self) -> "DatabaseConnection":
        """
        Connect on entering the context.

        Returns
        -------
        DatabaseConnection
            This instance, with the engine and session factory ready.
        """

        self.connect()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """
        Disconnect on leaving the context.

        Parameters
        ----------
        exc_type : type of BaseException or None
            Exception class raised inside the block, if any.
        exc_value : BaseException or None
            Exception instance raised inside the block, if any.
        traceback : types.TracebackType or None
            Traceback of the exception, if any.

        Returns
        -------
        None
            Exceptions raised inside the block are never suppressed.
        """

        self.disconnect()