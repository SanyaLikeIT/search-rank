CREATE TABLE IF NOT EXISTS events (
 event_id UUID, request_id UUID, session_id UUID, user_id UUID,
 action Enum8('search'=1,'impression'=2,'click'=3,'add_to_cart'=4,'purchase'=5),
 position UInt16, product_id String, version String, variant LowCardinality(String),
 timestamp DateTime64(6,'UTC'), simulated Bool, results UInt16, query_hash String
) ENGINE=ReplacingMergeTree ORDER BY (simulated,version,event_id);
CREATE VIEW IF NOT EXISTS unique_events AS SELECT * FROM events FINAL;
CREATE VIEW IF NOT EXISTS searches AS
 SELECT simulated,version,variant,count() AS searches,avg(results=0) AS zero_rate,
 avg(dateDiff('second',previous_time,timestamp)<=300 AND previous_hash!='' AND query_hash!=previous_hash) AS reformulation_rate
 FROM (SELECT *, lagInFrame(query_hash,1,'') OVER w AS previous_hash,
 lagInFrame(timestamp,1) OVER w AS previous_time FROM unique_events WHERE action='search'
 WINDOW w AS (PARTITION BY simulated,version,variant,user_id,session_id ORDER BY timestamp,event_id))
 GROUP BY simulated,version,variant;
CREATE VIEW IF NOT EXISTS funnel AS
 SELECT simulated,version,variant,user_id,session_id,request_id,product_id,position,
 windowFunnel(1800)(toDateTime(timestamp),action='impression',action='click',action='add_to_cart',action='purchase') AS step
 FROM unique_events WHERE action!='search'
 GROUP BY simulated,version,variant,user_id,session_id,request_id,product_id,position;
CREATE VIEW IF NOT EXISTS position_metrics AS
 SELECT simulated,version,variant,position,countIf(step>=1) AS impressions,
 countIf(step>=2)/nullIf(countIf(step>=1),0) AS ctr,countIf(step>=3) AS carts,countIf(step=4) AS purchases
 FROM funnel GROUP BY simulated,version,variant,position;
CREATE VIEW IF NOT EXISTS session_metrics AS
 SELECT s.simulated,s.version,s.variant,uniqExactIf((s.user_id,s.session_id),f.step>=2)/uniqExact((s.user_id,s.session_id)) AS session_click_rate
 FROM (SELECT * FROM unique_events WHERE action='search') s LEFT JOIN funnel f
 USING (simulated,version,variant,user_id,session_id,request_id)
 GROUP BY s.simulated,s.version,s.variant;
