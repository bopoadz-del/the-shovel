"""WhatsApp: what is sent to the platform's number comes in, and, as a part
of its own, a user asks from their own phone and results go there.

``client`` talks to Meta and to nobody else; ``store`` keeps the connected
phones and what came in; ``render`` turns a stored answer into messages;
``service`` runs it. What goes out is recorded in app/core/deliveries.py.

Off by default. Each part is on only with its switch and every setting it
needs, and never on premise.
"""
from app.core import features, turn_facts

#: The number is connected: what people send to it comes in. This alone sends
#: nothing: no reply goes to anyone, whoever writes.
LINE = features.register(features.Feature("whatsapp_line", "WHATSAPP_ENABLED", needs=(
    "WHATSAPP_PHONE_NUMBER_ID", "WHATSAPP_BUSINESS_ACCOUNT_ID", "WHATSAPP_NUMBER",
    "WHATSAPP_APP_SECRET", "WHATSAPP_VERIFY_TOKEN"), outside=True))
#: A user connects their own phone, asks from it and is answered there.
#: Everything the platform sends over WhatsApp is this part's.
FEATURE = features.register(features.Feature("whatsapp", "WHATSAPP_ASK_ENABLED", needs=(
    "WHATSAPP_ACCESS_TOKEN", "WHATSAPP_GRAPH_VERSION"), outside=True, requires=(LINE.name,)))
turn_facts.dated_by(FEATURE.name)
