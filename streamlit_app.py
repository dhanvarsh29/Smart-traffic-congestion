from datetime import datetime
from threading import Lock

import folium
import networkx as nx
import osmnx as ox
import requests
import streamlit as st


API_URL = "http://127.0.0.1:5000/predict"

LOCATION_MAP = {
    "Adyar": (13.0067, 80.2570),
    "Besant Nagar": (13.0003, 80.2667),
    "IIT Madras": (12.9916, 80.2337),
    "Thiruvanmiyur": (12.9830, 80.2594),
}

TRAFFIC_WEIGHT = {"Low": 1, "Medium": 5, "High": 10}
MAX_USERS_PER_ROUTE = 5
USAGE_RESET_MINUTES = 10


def generate_traffic_signals(hour: int):
    if 7 <= hour <= 10 or 17 <= hour <= 20:
        return 120, 20
    if 11 <= hour <= 16:
        return 80, 35
    return 40, 55


def predict_traffic_level(destination: str, hour: int):
    latitude, longitude = LOCATION_MAP[destination]
    vehicle_count, avg_speed = generate_traffic_signals(hour)
    day_type = 1 if datetime.now().weekday() >= 5 else 0

    payload = {
        "latitude": latitude,
        "longitude": longitude,
        "hour": int(hour),
        "day_type": int(day_type),
        "vehicle_count": int(vehicle_count),
        "avg_speed": int(avg_speed),
    }

    response = requests.post(API_URL, json=payload, timeout=10)
    response.raise_for_status()
    result = response.json()
    return result, payload


@st.cache_resource(show_spinner=False)
def load_road_graph():
    return ox.graph_from_place("Adyar, Chennai, India", network_type="drive")


def route_length_m(graph, route):
    total = 0.0
    for u, v in zip(route[:-1], route[1:]):
        edges = graph.get_edge_data(u, v)
        if not edges:
            continue
        min_length = min(edge_attrs.get("length", 0.0) for edge_attrs in edges.values())
        total += min_length
    return total


@st.cache_resource(show_spinner=False)
def get_route_usage_store():
    return {
        "route_usage": {"route1": 0, "route2": 0},
        "last_reset": datetime.now(),
        "lock": Lock(),
    }


def maybe_reset_route_usage(route_store) -> bool:
    with route_store["lock"]:
        elapsed_minutes = (
            datetime.now() - route_store["last_reset"]
        ).total_seconds() / 60
        if elapsed_minutes >= USAGE_RESET_MINUTES:
            route_store["route_usage"] = {"route1": 0, "route2": 0}
            route_store["last_reset"] = datetime.now()
            return True
    return False


def assign_dynamic_route(route_store, route1, route2):
    route_usage = route_store["route_usage"]

    # Requested policy: route2 is selected once route1 usage passes threshold.
    with route_store["lock"]:
        if route_usage["route1"] > MAX_USERS_PER_ROUTE and route2 is not None:
            selected_key = "route2"
            selected_route = route2
            reason = "less congested due to lower usage"
        else:
            selected_key = "route1"
            selected_route = route1
            if route_usage["route1"] > MAX_USERS_PER_ROUTE and route2 is None:
                reason = "alternate path unavailable, continuing on Route 1"
            else:
                reason = "primary path under usage threshold"

        route_usage[selected_key] += 1
        usage_snapshot = dict(route_usage)

    return selected_key, selected_route, reason, usage_snapshot


def build_base_map(source: str, destination: str):
    map_obj = folium.Map(location=[13.0067, 80.2570], zoom_start=13, tiles="OpenStreetMap")

    src_lat, src_lon = LOCATION_MAP[source]
    dst_lat, dst_lon = LOCATION_MAP[destination]

    folium.Marker(
        [src_lat, src_lon],
        tooltip="Source",
        popup=f"Source: {source}",
        icon=folium.Icon(color="green", icon="play"),
    ).add_to(map_obj)

    folium.Marker(
        [dst_lat, dst_lon],
        tooltip="Destination",
        popup=f"Destination: {destination}",
        icon=folium.Icon(color="red", icon="stop"),
    ).add_to(map_obj)

    return map_obj


def build_route_map(graph, source: str, destination: str, best_route, alt_route=None):
    # Create base map centered on route midpoint
    avg_lat = sum(graph.nodes[n]["y"] for n in best_route) / len(best_route)
    avg_lon = sum(graph.nodes[n]["x"] for n in best_route) / len(best_route)
    map_obj = folium.Map(location=[avg_lat, avg_lon], zoom_start=14, tiles="OpenStreetMap")

    # Draw route lines explicitly from graph node coordinates for consistent rendering.
    best_coords = [(graph.nodes[n]["y"], graph.nodes[n]["x"]) for n in best_route]
    folium.PolyLine(
        locations=best_coords,
        color="#1565c0",
        weight=7,
        opacity=0.95,
        tooltip="Recommended route",
    ).add_to(map_obj)

    if alt_route:
        alt_coords = [(graph.nodes[n]["y"], graph.nodes[n]["x"]) for n in alt_route]
        folium.PolyLine(
            locations=alt_coords,
            color="#616161",
            weight=4,
            opacity=0.9,
            tooltip="Alternate route",
        ).add_to(map_obj)

    src_lat, src_lon = LOCATION_MAP[source]
    dst_lat, dst_lon = LOCATION_MAP[destination]
    folium.Marker(
        [src_lat, src_lon],
        tooltip="Source",
        popup=f"Source: {source}",
        icon=folium.Icon(color="green", icon="play"),
    ).add_to(map_obj)
    folium.Marker(
        [dst_lat, dst_lon],
        tooltip="Destination",
        popup=f"Destination: {destination}",
        icon=folium.Icon(color="red", icon="stop"),
    ).add_to(map_obj)

    return map_obj


def render_result(level: str):
    if level == "Low":
        color, text = "#2e7d32", "Smooth Traffic"
    elif level == "Medium":
        color, text = "#f9a825", "Moderate Traffic"
    else:
        color, text = "#c62828", "Heavy Traffic"

    st.markdown(
        f"""
        <div style="
            padding: 1rem;
            border-radius: 0.75rem;
            border: 2px solid {color};
            background-color: #fafafa;
            text-align: center;
            margin-top: 1rem;
            margin-bottom: 1rem;
        ">
            <h3 style="color:{color}; margin:0;">Congestion Level: {level}</h3>
            <p style="font-size:1.1rem; margin:0.5rem 0 0 0;"><b>{text}</b></p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title="Smart Traffic Predictor", layout="centered")
    st.title("Smart Traffic Predictor")
    st.caption("Predict traffic congestion based on location and time.")

    route_store = get_route_usage_store()
    if maybe_reset_route_usage(route_store):
        st.info("Route usage counters were auto-reset for real-time simulation.")

    if st.button("Reset Route Usage Counters", use_container_width=True):
        with route_store["lock"]:
            route_store["route_usage"] = {"route1": 0, "route2": 0}
            route_store["last_reset"] = datetime.now()
        st.success("Route usage counters reset.")

    source = st.selectbox("Source location", list(LOCATION_MAP.keys()), index=0)
    destination = st.selectbox("Destination location", list(LOCATION_MAP.keys()), index=1)
    hour = st.slider("Select hour of day", min_value=0, max_value=23, value=9, step=1)

    st.write(f"Route: {source} -> {destination}")

    initial_map = build_base_map(source, destination)
    st.components.v1.html(initial_map._repr_html_(), height=460)

    if st.button("Predict Congestion", use_container_width=True):
        if source == destination:
            st.warning("Please choose different source and destination.")
            return

        try:
            result, payload = predict_traffic_level(destination, hour)
            level = result.get("congestion_level", "Unknown")
            probs = result.get("prediction_probabilities", {})
            traffic_weight = TRAFFIC_WEIGHT.get(level, 5)

            road_graph = load_road_graph()

            src_lat, src_lon = LOCATION_MAP[source]
            dst_lat, dst_lon = LOCATION_MAP[destination]

            orig_node = ox.distance.nearest_nodes(road_graph, src_lon, src_lat)
            dest_node = ox.distance.nearest_nodes(road_graph, dst_lon, dst_lat)

            # Dijkstra on road network with edge length as distance weight.
            best_route = nx.shortest_path(
                road_graph,
                orig_node,
                dest_node,
                weight="length",
                method="dijkstra",
            )

            alt_route = None
            try:
                k_paths = list(
                    ox.routing.k_shortest_paths(
                        road_graph,
                        orig_node,
                        dest_node,
                        k=2,
                        weight="length",
                    )
                )
                if len(k_paths) > 1:
                    alt_route = k_paths[1]
            except Exception:
                alt_route = None

            best_distance_m = route_length_m(road_graph, best_route)
            best_cost = best_distance_m + traffic_weight

            selected_key, selected_route, selection_reason, usage_snapshot = assign_dynamic_route(
                route_store,
                best_route,
                alt_route,
            )
            selected_name = "Route 1" if selected_key == "route1" else "Route 2"

            non_selected_route = alt_route if selected_key == "route1" else best_route

            render_result(level)
            st.success(
                f"Recommended Route: {selected_name} ({selection_reason})"
            )
            st.write(f"Route Path: {source} -> {destination} (via real roads)")
            st.write(f"ML Predicted Congestion Level: {level}")

            selected_distance_m = route_length_m(road_graph, selected_route)
            selected_cost = selected_distance_m + traffic_weight
            st.write(f"Recommended Distance: {selected_distance_m / 1000:.2f} km")
            st.write(f"Recommended Route Cost (distance + traffic): {selected_cost:.2f}")

            st.subheader("Route Usage (Demo)")
            st.write(
                f"Route 1 users: {usage_snapshot['route1']} | "
                f"Route 2 users: {usage_snapshot['route2']}"
            )
            st.write(f"Threshold per route: {MAX_USERS_PER_ROUTE}")

            if alt_route:
                alt_distance_m = route_length_m(road_graph, alt_route)
                alt_cost = alt_distance_m + traffic_weight
                st.write("Alternate Route: Available")
                st.write(f"Alternate Distance: {alt_distance_m / 1000:.2f} km")
                st.write(f"Alternate Route Cost: {alt_cost:.2f}")

            route_map = build_route_map(
                road_graph,
                source,
                destination,
                selected_route,
                non_selected_route,
            )
            st.components.v1.html(route_map._repr_html_(), height=460)

            if probs:
                st.subheader("Prediction Probabilities")
                st.json(probs)

            st.info(
                "Generated Inputs -> "
                f"Vehicle Count: {payload['vehicle_count']}, "
                f"Avg Speed: {payload['avg_speed']}, Day Type: {payload['day_type']}"
            )
        except requests.RequestException as exc:
            st.error(f"Could not connect to Flask API at {API_URL}. Error: {exc}")
        except Exception as exc:
            st.error(f"Routing error while loading OSM road network or path: {exc}")


if __name__ == "__main__":
    main()
