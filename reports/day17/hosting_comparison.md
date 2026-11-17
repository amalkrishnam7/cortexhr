## 15 Hosting Comparison and Selection

Four cloud hosting platforms were evaluated for deploying the CortexHR application: Vercel, Railway, Render, and Fly.io.

The comparison considers memory limits, sleep behaviour, build limits, pricing, Python/FastAPI support, and GitHub integration.

### Hosting Comparison

| Feature | Vercel | Railway | Render | Fly.io |
|---|---|---|---|---|
| Free RAM | 2 GB per Function | 512 MB (Free tier) | 512 MB (Free instance) | No permanent free tier |
| Paid RAM | 2 GB Hobby Function | Configurable, up to 48 GB per service on Hobby | 512 MB from $7/month; 2 GB from $25/month | 1 GB shared CPU example: approximately $8.78/month |
| Sleep Behaviour | Serverless execution; cold starts possible | Optional sleep after inactivity | Free instances sleep after 15 minutes of inactivity | Automatic stop/start can be configured |
| Build Limits | 45-minute build duration on Hobby | 10 minutes Free; 40 minutes Hobby | 500 build pipeline minutes/month on Hobby workspace | Remote builds; no comparable monthly build-minute allowance listed |
| Starting Monthly Price | Free Hobby plan; Pro from $20/month | $5/month Hobby minimum, including $5 usage credit | Free tier; paid instances from $7/month | Pay-as-you-go |


### Selected Hosting Platform: Railway

Railway Hobby was selected for the initial deployment of CortexHR.

**Reasons for selection:**

1. CortexHR contains multiple machine-learning models that need to be loaded during application startup.
2. The project requires two independent backend services: the CortexHR prediction API and the Mock HR service.
3. Railway supports persistent Python services and configurable memory allocation.
4. It provides GitHub integration for automatic deployment from the repository.
5. It supports environment variables for connecting the CortexHR API to the Mock HR service.

The Railway Hobby plan has a minimum monthly cost of $5, which includes $5 of usage credit. Additional resource consumption may increase the monthly bill.

### Deployment Architecture

The application will use the following deployment structure:

- **CortexHR API:** FastAPI application providing attendance anomaly detection, payroll anomaly detection, attrition prediction, chatbot, pay-band recommendation, resume ranking, and workforce forecasting.
- **Mock HR Service:** Separate FastAPI service providing authentication and employee-related demo data.
- **Frontend:** A simple user interface allowing users to try a model prediction without accessing the API documentation.

The CortexHR API will communicate with the Mock HR service using the `MOCK_HR_URL` environment variable.

### Resource and Scalability Considerations

The application may experience increased memory consumption and response times when multiple users submit prediction requests simultaneously.

Potential bottlenecks include:

- Machine-learning model memory consumption.
- CPU usage during simultaneous predictions.
- In-memory chatbot session storage.
- Multiple requests waiting for model inference.
- Cold starts and service availability.

A concurrent-user load test will be conducted to evaluate the application's performance under 100 simultaneous users. Response times, error rates, CPU usage, and memory consumption will be recorded.

