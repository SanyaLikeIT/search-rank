CREATE TABLE IF NOT EXISTS migrations (version integer PRIMARY KEY);
CREATE TABLE IF NOT EXISTS catalogs (
    catalog text PRIMARY KEY CHECK(length(catalog)=64),
    product_count bigint NOT NULL CHECK(product_count>0)
);
CREATE TABLE IF NOT EXISTS experiments (
    experiment text PRIMARY KEY,
    catalog text NOT NULL REFERENCES catalogs,
    params jsonb NOT NULL CHECK(jsonb_typeof(params)='object')
);
CREATE TABLE IF NOT EXISTS assignments (
    experiment text NOT NULL REFERENCES experiments,
    user_id uuid NOT NULL,
    variant char NOT NULL CHECK(variant IN ('A','B')),
    PRIMARY KEY (experiment, user_id)
);
INSERT INTO migrations VALUES (1) ON CONFLICT DO NOTHING;
