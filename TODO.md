# TODO: Fix OSM Routing in Streamlit App

## Steps:
- [x] 1. Create TODO.md (done)
- [x] 2. Refactor build_route_map(): Replaced deprecated ox.plot_route_folium with manual route_coords extraction and folium.PolyLine for best_route (edit successful)
- [x] 3. Test changes: Fixed requirements.txt (removed invalid activate line), installed/verified deps via pip install -r requirements.txt (all satisfied in .venv incl. folium==0.20.0, osmnx==2.1.0, networkx==3.6.1). Streamlit server running at http://localhost:8503 – previous folium import fixed.
- [x] 4. Mark complete
