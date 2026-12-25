# BOQ rate card — observed unit rates by asset type (median and interquartile range)

Generated from `app/lib/data/boq_rate_card.json` by scripts/kb_from_code.py; edit the source, not this copy.

The platform's rate card: observed unit rates by trade category, asset type and currency. 
Source: session 2026-07-01; incl a general building rate book; + a 2012 clinic fit-out BOQ (observed AED MEP lump sums); + published SAR MEP reference cells (AECOM 2024 / T&T KSAMI 2025), cell-level source field.

n = number of observed BOQ lines; p25/p75 = interquartile range. Rates are indicative 
for estimating; always prefer a project's own priced BOQ. A rate whose unit was not recorded 
prices nothing: it is listed for the record only.

## Buildings/Towers — AED

| Category | Unit | n | Median | p25 | p75 | Source |
|---|---|---|---|---|---|---|
| Concrete | m3 | 45 | 361.0 | 357.0 | 410.0 |  |
| Concrete | m2 | 16 | 91.0 | 43.0 | 128.86 |  |
| Concrete | m | 11 | 25.65 | 19.0 | 35.27 |  |
| Concrete | t | 4 | 3324.0 | 3324.0 | 3324.0 |  |
| Earthworks/Excavation | m3 | 7 | 31.0 | 20.0 | 61.11 |  |
| Electrical (MEP) | no | 4 | 250.0 | 250.0 | 250.0 |  |
| Finishes | m2 | 122 | 38.0 | 35.0 | 50.0 |  |
| Finishes | no | 11 | 910.0 | 910.0 | 1452.0 |  |
| Finishes | m | 9 | 50.0 | 50.0 | 100.0 |  |
| Finishes | ls | 3 | 1331.0 | 920.0 | 25000.0 |  |
| Masonry/Blockwork | m2 | 8 | 88.0 | 77.0 | 108.0 |  |
| Masonry/Blockwork | m | 4 | 12.62 | 11.23 | 15.54 |  |
| Other/Uncategorized | m2 | 63 | 113.0 | 60.0 | 138.91 |  |
| Other/Uncategorized | m3 | 44 | 422.5 | 414.0 | 552.26 |  |
| Other/Uncategorized | no | 14 | 1950.5 | 665.38 | 4094.0 |  |
| Other/Uncategorized | t | 11 | 3324.0 | 3324.0 | 3324.0 |  |
| Other/Uncategorized | m | 7 | 37.01 | 35.27 | 54.95 |  |
| Other/Uncategorized | ls | 4 | 2800.0 | 1800.0 | 83113.42 |  |
| Piling/Foundations | m2 | 4 | 92.46 | 90.0 | 95.0 |  |
| Piling/Foundations | m3 | 4 | 367.0 | 367.0 | 564.9 |  |
| Roads/Paving | m | 2 | 54.95 | 54.95 | 54.95 |  |
| Sanitary/Accessories | no | 8 | 950.0 | 500.0 | 2800.0 |  |
| Sanitary/Accessories | ls | 3 | 800.0 | 500.0 | 1400.0 |  |
| Windows/Doors/Facade | m2 | 24 | 170.0 | 140.0 | 910.0 |  |
| Windows/Doors/Facade | no | 11 | 3000.0 | 2850.0 | 3000.0 |  |
| Mechanical/HVAC (MEP) | ls | 2 | 26525.0 | 15800.0 | 37250.0 |  |
| Fire Protection | ls | 1 | 13200.0 | 13200.0 | 13200.0 |  |

## Buildings/Towers — SAR

| Category | Unit | n | Median | p25 | p75 | Source |
|---|---|---|---|---|---|---|
| Concrete | m3 | 3 | 1400.0 | 1350.0 | 1450.0 |  |
| Electrical (MEP) | ls | 5 | 75000.0 | 55000.0 | 350000.0 |  |
| Finishes | m2 | 6 | 415.0 | 280.0 | 850.0 |  |
| Fire Protection | ls | 2 | 157500.0 | 95000.0 | 220000.0 |  |
| Landscape/Softscape | ls | 2 | 207500.0 | 95000.0 | 320000.0 |  |
| Landscape/Softscape | m | 2 | 960.0 | 120.0 | 1800.0 |  |
| Landscape/Softscape | m2 | 2 | 400.0 | 250.0 | 550.0 |  |
| Masonry/Blockwork | m2 | 2 | 565.0 | 280.0 | 850.0 |  |
| Mechanical/HVAC (MEP) | ls | 4 | 75000.0 | 75000.0 | 95000.0 |  |
| Other/Uncategorized | ls | 20 | 90000.0 | 45000.0 | 180000.0 |  |
| Other/Uncategorized | m2 | 13 | 550.0 | 350.0 | 850.0 |  |
| Other/Uncategorized | m | 8 | 615.0 | 380.0 | 2800.0 |  |
| Other/Uncategorized | m3 | 3 | 2200.0 | 1200.0 | 12000.0 |  |
| Other/Uncategorized | no | 3 | 120000.0 | 55000.0 | 280000.0 |  |
| Pipework/Drainage | ls | 2 | 65000.0 | 35000.0 | 95000.0 |  |
| Structural Steel | mt | 2 | 9000.0 | 8500.0 | 9500.0 |  |
| Waterproofing/Insulation | m2 | 4 | 150.0 | 120.0 | 350.0 |  |
| Windows/Doors/Facade | m2 | 6 | 1375.0 | 950.0 | 2200.0 |  |
| Windows/Doors/Facade | no | 2 | 61500.0 | 28000.0 | 95000.0 |  |
| Electrical (MEP) | m | 0 | 85.0 | 45.0 | 160.0 | AECOM Middle East Handbook 2024 (electrical containment, per m) |
| Fire Protection | no | 0 | 450.0 | 180.0 | 850.0 | AECOM Middle East Handbook 2024 (fire detection/alarm point) |
| Mechanical/HVAC (MEP) | m2 | 0 | 1200.0 | 650.0 | 2200.0 | Turner & Townsend KSAMI 2025 (HVAC ductwork, per m2 served area) |
| Pipework/Drainage | m2 | 0 | 650.0 | 350.0 | 1200.0 | AECOM Middle East Handbook 2024 (plumbing/sanitary, per m2 built area) |
| Sanitary/Accessories | m2 | 0 | 650.0 | 350.0 | 1200.0 | AECOM Middle East Handbook 2024 (plumbing/sanitary, per m2 built area) |

## Data Center — USD

| Category | Unit | n | Median | p25 | p75 | Source |
|---|---|---|---|---|---|---|
| Concrete | m2 | 2 | 127.5 | 110.0 | 145.0 |  |
| Earthworks/Excavation | m3 | 2 | 23.5 | 12.0 | 35.0 |  |
| Electrical (MEP) | no | 21 | 650.0 | 280.0 | 45000.0 |  |
| Electrical (MEP) | ls | 15 | 2200000.0 | 850000.0 | 8500000.0 |  |
| Electrical (MEP) | m | 6 | 107.5 | 65.0 | 120.0 |  |
| Electrical (MEP) | bay | 2 | 1525000.0 | 850000.0 | 2200000.0 |  |
| Finishes | m2 | 5 | 55.0 | 35.0 | 75.0 |  |
| Fire Protection | ls | 7 | 1681818.0 | 850000.0 | 2775000.0 |  |
| Mechanical/HVAC (MEP) | ls | 15 | 1800000.0 | 850000.0 | 6500000.0 |  |
| Mechanical/HVAC (MEP) | no | 12 | 90000.0 | 45000.0 | 850000.0 |  |
| Other/Uncategorized | ls | 156 | 650000.0 | 280000.0 | 1800000.0 |  |
| Other/Uncategorized | no | 54 | 28000.0 | 3500.0 | 120000.0 |  |
| Other/Uncategorized | m | 12 | 75.0 | 28.0 | 180.0 |  |
| Other/Uncategorized | m2 | 10 | 85.0 | 65.0 | 120.0 |  |
| Other/Uncategorized | months | 6 | 40000.0 | 35000.0 | 85000.0 |  |
| Pipework/Drainage | ls | 4 | 925000.0 | 650000.0 | 1800000.0 |  |
| Pipework/Drainage | m | 3 | 450.0 | 35.0 | 450.0 |  |
| Preliminaries/General | ls | 5 | 650000.0 | 650000.0 | 850000.0 |  |
| Roads/Paving | m | 2 | 750.0 | 650.0 | 850.0 |  |
| Structural Steel | ton | 2 | 2500.0 | 2200.0 | 2800.0 |  |
| Waterproofing/Insulation | m2 | 3 | 45.0 | 12.0 | 180.0 |  |
| Windows/Doors/Facade | m | 2 | 685.0 | 520.0 | 850.0 |  |
| Windows/Doors/Facade | no | 2 | 5650.0 | 2800.0 | 8500.0 |  |

## Infrastructure — SAR

| Category | Unit | n | Median | p25 | p75 | Source |
|---|---|---|---|---|---|---|
| Demolition | m | 9 | 61.0 | 36.0 | 108.0 |  |
| Demolition | no | 5 | 1185.0 | 1185.0 | 1275.0 |  |
| Demolition | m2 | 2 | 35.5 | 31.0 | 40.0 |  |
| Earthworks/Excavation | m | 43 | 1550.0 | 1144.0 | 1989.0 |  |
| Earthworks/Excavation | not recorded | 3 | 21.75 | 18.25 | 27.85 |  |
| Landscape/Softscape | not recorded | 2 | 160000.0 | 160000.0 | 160000.0 |  |
| Other/Uncategorized | no | 61 | 20618.81 | 12251.75 | 43628.19 |  |
| Other/Uncategorized | not recorded | 32 | 32871.13 | 11056.46 | 105005.02 |  |
| Other/Uncategorized | m | 24 | 1107.5 | 819.0 | 1399.0 |  |
| Other/Uncategorized | months | 2 | 20500.0 | 18000.0 | 23000.0 |  |
| Pipework/Drainage | m | 41 | 3390.0 | 2050.0 | 4150.0 |  |
| Pipework/Drainage | no | 3 | 32350.0 | 18215.0 | 42295.0 |  |
| Preliminaries/General | ls | 5 | 250000.0 | 90000.0 | 400000.0 |  |
| Preliminaries/General | not recorded | 2 | 0.15 | 0.15 | 0.15 |  |

## Villas — SAR

| Category | Unit | n | Median | p25 | p75 | Source |
|---|---|---|---|---|---|---|
| Concrete | m3 | 3 | 1400.0 | 1350.0 | 1450.0 |  |
| Electrical (MEP) | ls | 5 | 75000.0 | 55000.0 | 350000.0 |  |
| Finishes | m2 | 6 | 415.0 | 280.0 | 850.0 |  |
| Fire Protection | ls | 2 | 157500.0 | 95000.0 | 220000.0 |  |
| Landscape/Softscape | ls | 2 | 207500.0 | 95000.0 | 320000.0 |  |
| Landscape/Softscape | m | 2 | 960.0 | 120.0 | 1800.0 |  |
| Landscape/Softscape | m2 | 2 | 400.0 | 250.0 | 550.0 |  |
| Masonry/Blockwork | m2 | 2 | 565.0 | 280.0 | 850.0 |  |
| Mechanical/HVAC (MEP) | ls | 4 | 75000.0 | 75000.0 | 95000.0 |  |
| Other/Uncategorized | ls | 20 | 90000.0 | 45000.0 | 180000.0 |  |
| Other/Uncategorized | m2 | 13 | 550.0 | 350.0 | 850.0 |  |
| Other/Uncategorized | m | 8 | 615.0 | 380.0 | 2800.0 |  |
| Other/Uncategorized | m3 | 3 | 2200.0 | 1200.0 | 12000.0 |  |
| Other/Uncategorized | no | 3 | 120000.0 | 55000.0 | 280000.0 |  |
| Pipework/Drainage | ls | 2 | 65000.0 | 35000.0 | 95000.0 |  |
| Structural Steel | mt | 2 | 9000.0 | 8500.0 | 9500.0 |  |
| Waterproofing/Insulation | m2 | 4 | 150.0 | 120.0 | 350.0 |  |
| Windows/Doors/Facade | m2 | 6 | 1375.0 | 950.0 | 2200.0 |  |
| Windows/Doors/Facade | no | 2 | 61500.0 | 28000.0 | 95000.0 |  |

