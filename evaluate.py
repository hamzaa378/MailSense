"""Evaluate user-reviewed local email, never demo data."""
import json
from app import connect
from learning import reviewed,readiness,evaluate

def main():
    with connect() as db: rows=reviewed(db.execute('SELECT * FROM messages').fetchall())
    ready,counts,groups=readiness(rows); print('Counts:',counts,'Groups:',groups)
    if not ready: print('NOT READY: need at least 20 reviewed examples and 5 independent sender-domain/thread groups per represented class, at least two classes.'); return
    print(json.dumps(evaluate(rows),indent=2)); print('Exploratory uncalibrated scores; absent categories not evaluated; no automatic deployment.')
if __name__=='__main__': main()
