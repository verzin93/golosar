export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    // Only proxy files belonging to the public Whisper Tiny model.
    if (url.pathname.startsWith("/hf/")) {
      const modelPath = url.pathname.slice(4);
      const allowedPrefixes = [
        "onnx-community/whisper-tiny/",
        "onnx-community/whisper-small/"
      ];
      if (!allowedPrefixes.some(prefix => modelPath.startsWith(prefix)) || modelPath.includes("..")) {
        return new Response("Not found", { status: 404 });
      }

      if (request.method !== "GET" && request.method !== "HEAD") {
        return new Response("Method not allowed", { status: 405 });
      }

      const upstreamUrl = "https://huggingface.co/" + modelPath + url.search;
      const headers = new Headers();
      for (const name of ["range", "if-range", "if-none-match", "if-modified-since"]) {
        const value = request.headers.get(name);
        if (value) headers.set(name, value);
      }

      try {
        const upstream = await fetch(upstreamUrl, {
          method: request.method,
          headers,
          redirect: "follow"
        });

        const responseHeaders = new Headers(upstream.headers);
        responseHeaders.delete("set-cookie");
        responseHeaders.set("Access-Control-Allow-Origin", "*");
        responseHeaders.set("X-Content-Type-Options", "nosniff");

        return new Response(request.method === "HEAD" ? null : upstream.body, {
          status: upstream.status,
          statusText: upstream.statusText,
          headers: responseHeaders
        });
      } catch (error) {
        return new Response("Model download failed: " + String(error), {
          status: 502,
          headers: { "Access-Control-Allow-Origin": "*" }
        });
      }
    }

    return env.ASSETS.fetch(request);
  }
};
