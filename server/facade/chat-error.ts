// A chat that could not be answered, with the HTTP status that says why and any `details` a client can act on.
export class ChatError extends Error {
  declare status: number;
  declare details: Record<string, any>;
  constructor(status, message, details = {}) {
    super(message);
    this.status = status;
    this.details = details;
  }
}
