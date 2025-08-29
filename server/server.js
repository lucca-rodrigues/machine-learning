import http from "node:http";
import { Buffer } from "node:buffer";
import * as tf from "@tensorflow/tfjs-node";
import mobilenet from "@tensorflow-models/mobilenet";

const port = process.env.PORT || 3000;
let modelPromise = mobilenet.load();

const server = http.createServer(async (req, res) => {
  if (req.method === "POST" && req.url === "/predict") {
    let body = "";
    req.on("data", (chunk) => (body += chunk));
    req.on("end", async () => {
      try {
        const { imageBase64 } = JSON.parse(body);
        if (!imageBase64) throw new Error("Campo imageBase64 é obrigatório.");
        const buffer = Buffer.from(imageBase64, "base64");

        const imgTensor = tf.node.decodeImage(buffer).expandDims().toFloat().div(tf.scalar(255));

        const model = await modelPromise;
        const predictions = await model.classify(imgTensor);

        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ predictions }));
      } catch (err) {
        res.writeHead(400, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: err.message }));
      }
    });
  } else {
    res.writeHead(404, { "Content-Type": "text/plain" });
    res.end("Rota não encontrada");
  }
});

server.listen(port, () => {
  console.log(`Servidor rodando em http://localhost:${port}`);
});
