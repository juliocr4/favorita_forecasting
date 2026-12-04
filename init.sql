DROP SCHEMA IF EXISTS data;
CREATE SCHEMA IF NOT EXISTS data;

DROP SCHEMA IF EXISTS forecasts;
CREATE SCHEMA IF NOT EXISTS forecasts;

DROP TABLE IF EXISTS data.holidays;
CREATE TABLE data.holidays (
    holiday_id SERIAL PRIMARY KEY,
    "date" DATE,
    type TEXT,
    locale TEXT,
    locale_name TEXT,
    description TEXT,
    transferred BOOL
);

DROP TABLE IF EXISTS data.oil;
CREATE TABLE data.oil (
    "date" DATE PRIMARY KEY,
    dcoilwtico FLOAT
);

DROP TABLE IF EXISTS data.stores;
CREATE TABLE data.stores (
    store_nbr INT PRIMARY KEY,
    city TEXT,
    state TEXT,
    type TEXT,
    cluster INT
);

DROP TABLE IF EXISTS data.transactions;
CREATE TABLE data.transactions (
    "date" DATE,
    store_nbr INT,
    transactions INT,
    PRIMARY KEY ("date", store_nbr),
    CONSTRAINT fk_stores
        FOREIGN KEY (store_nbr)
        REFERENCES data.stores(store_nbr)
);

DROP TABLE IF EXISTS data.train;
CREATE TABLE data.train (
    id INT PRIMARY KEY,
    "date" DATE,
    store_nbr INT,
    family TEXT,
    sales FLOAT,
    onpromotion INT,
    CONSTRAINT fk_stores
        FOREIGN KEY (store_nbr)
        REFERENCES data.stores(store_nbr)
);

DROP TABLE IF EXISTS data.test;
CREATE TABLE data.test (
    id INT PRIMARY KEY,
    "date" DATE,
    store_nbr INT,
    family TEXT,
    onpromotion INT,
    CONSTRAINT fk_stores
        FOREIGN KEY (store_nbr)
        REFERENCES data.stores(store_nbr)
);

DROP TABLE IF EXISTS forecasts.fsales;
CREATE TABLE forecasts.fsales (
    forecast_id SERIAL PRIMARY KEY,
    forecast_date TIMESTAMPTZ NOT NULL DEFAULT now(),
    date DATE NOT NULL,
    store_nbr INTEGER NOT NULL,
    family TEXT NOT NULL,
    onpromotion INTEGER,
    city TEXT,
    state TEXT,
    type TEXT,
    cluster INTEGER,
    is_local BOOL,
    is_regional BOOL,
    is_national BOOL,
    model TEXT,
    model_version TEXT,
    sales FLOAT NOT NULL,
    CONSTRAINT fk_stores
        FOREIGN KEY (store_nbr)
        REFERENCES data.stores(store_nbr)
);
