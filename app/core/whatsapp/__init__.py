"""WhatsApp: a user asks from their own phone, and reads the answers there.

``client`` talks to Meta and to nobody else; ``store`` keeps the connected
phones and what came in; ``render`` turns a stored answer into messages;
``service`` runs it. What goes out is recorded in app/core/deliveries.py.

Off by default. It is on only with its switch and every setting it needs, and
never on premise.
"""
from app.core import features, turn_facts

FEATURE = features.register(features.Feature("whatsapp", "WHATSAPP_ENABLED", needs=(
    "WHATSAPP_PHONE_NUMBER_ID", "WHATSAPP_BUSINESS_ACCOUNT_ID", "WHATSAPP_NUMBER", "WHATSAPP_ACCESS_TOKEN",
    "WHATSAPP_APP_SECRET", "WHATSAPP_VERIFY_TOKEN", "WHATSAPP_GRAPH_VERSION"), outside=True))
turn_facts.dated_by(FEATURE.name)
