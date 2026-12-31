"""
API Route configuration and setup.
"""

from fastapi import FastAPI


def setup_routes(app: FastAPI):
    """Register all API routes with the application."""

    # Import route routers
    from api.auth_routes import router as auth_router
    from api.acquire_routes import router as acquire_router
    from api.calibration_routes import router as calibration_router
    from api.adjustment_routes import router as adjustment_router
    from api.analysis_routes import router as analysis_router
    from api.visualization_routes import router as visualization_router
    from api.statistics_routes import router as statistics_router
    from api.storage_routes import router as storage_router
    from api.report_routes import router as report_router
    from api.traceability_routes import router as traceability_router
    from api.classification_routes import router as classification_router

    # Auth routes (public)
    app.include_router(auth_router, prefix="/api/v1/auth", tags=["Authentication"])

    # Protected routers with prefixes
    app.include_router(acquire_router, prefix="/api/v1/acquire", tags=["Acquisition"])
    app.include_router(calibration_router, prefix="/api/v1/calibrate", tags=["Calibration"])
    app.include_router(adjustment_router, prefix="/api/v1/adjust", tags=["Adjustment"])
    app.include_router(analysis_router, prefix="/api/v1/analyze", tags=["Analysis"])
    app.include_router(classification_router, prefix="/api/v1/classify", tags=["Classification"])
    app.include_router(visualization_router, prefix="/api/v1/visualize", tags=["Visualization"])
    app.include_router(statistics_router, prefix="/api/v1/statistics", tags=["Statistics"])
    app.include_router(storage_router, prefix="/api/v1/storage", tags=["Storage"])
    app.include_router(report_router, prefix="/api/v1/reports", tags=["Reports"])
    app.include_router(traceability_router, prefix="/api/v1/traceability", tags=["Traceability"])

    print("[OK] API routes registered successfully")

    # Debug: List all analysis endpoints
    all_routes = []
    for route in app.routes:
        if hasattr(route, 'routes'):
            all_routes.extend(route.routes)
        else:
            all_routes.append(route)
    analysis_paths = [route.path for route in all_routes if hasattr(route, 'path') and '/analyze' in route.path]
    print(f"  Analysis endpoints ({len(analysis_paths)}):")
    for path in sorted(analysis_paths):
        print(f"    - {path}")
